"""Check trusted manifest selection and target planning without network access."""

import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[4] / ".github/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    activation = importlib.import_module("third_party_activation")
    planner = importlib.import_module("third_party_refresh_targets")

TARGET = "9.2.0-950-x86_64"
BEFORE = "a" * 40
SOURCE = "b" * 40


class ActivationTest(unittest.TestCase):
    def setUp(self):
        self.source = dict(
            id=2,
            repository_id=1,
            head_repository_id=1,
            head_branch="main",
            head_sha=SOURCE,
        )
        self.manifest_artifact = dict(
            id=20,
            name="sgl-ci-tp-manifest-v3-" + TARGET,
            expired=False,
            workflow_run=self.source,
        )
        self.bundles_artifact = dict(
            id=21,
            name="sgl-ci-tp-bundles-v3-" + TARGET,
            expired=False,
            workflow_run=self.source,
        )
        self.artifacts = [self.manifest_artifact]
        self.bundle_artifacts = [self.bundles_artifact]
        self.responses = {
            f"actions/artifacts?name={self.manifest_artifact['name']}&per_page=100": {
                "artifacts": self.artifacts
            },
            f"actions/artifacts?name={self.bundles_artifact['name']}&per_page=100": {
                "artifacts": self.bundle_artifacts
            },
            f"actions/artifacts?name=sgl-ci-tp-verified-v3-{TARGET}&per_page=100": {
                "artifacts": []
            },
            "actions/runs/2": dict(
                self.source,
                path=".github/workflows/third-party-refresh.yml",
                event="push",
            ),
            "branches/main": {"commit": {"sha": SOURCE}},
        }
        env = patch.dict(os.environ, TARGET=TARGET, GITHUB_REPOSITORY_ID="1")
        env.start()
        self.addCleanup(env.stop)
        api = patch.object(activation, "api", side_effect=self.responses.__getitem__)
        api.start()
        self.addCleanup(api.stop)

    def test_newest_run_then_newest_artifact_within_that_run(self):
        older = dict(
            self.manifest_artifact, id=90, workflow_run=dict(self.source, id=1)
        )
        latest = dict(self.manifest_artifact, id=22)
        self.artifacts.extend([older, latest])
        older_bundles = dict(
            self.bundles_artifact, id=91, workflow_run=dict(self.source, id=1)
        )
        latest_bundles = dict(self.bundles_artifact, id=23)
        self.bundle_artifacts.extend([older_bundles, latest_bundles])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outputs"
            with patch.dict(os.environ, GITHUB_OUTPUT=str(path)):
                activation.main()
            self.assertEqual(
                path.read_text(),
                "run_id=2\n"
                "artifact_id=22\n"
                "bundles_artifact_id=23\n"
                "legacy_artifact=false\n",
            )

    def test_missing_expired_or_untrusted_artifacts(self):
        for invalid in (
            [],
            [dict(self.manifest_artifact, expired=True)],
            [
                dict(
                    self.manifest_artifact,
                    name=self.manifest_artifact["name"] + "-extra",
                )
            ],
            [dict(self.manifest_artifact, workflow_run=None)],
            [
                dict(
                    self.manifest_artifact,
                    workflow_run=dict(self.source, head_repository_id=8),
                )
            ],
            [
                dict(
                    self.manifest_artifact,
                    workflow_run=dict(self.source, repository_id=8),
                )
            ],
            [
                dict(
                    self.manifest_artifact,
                    workflow_run=dict(self.source, head_branch="other"),
                )
            ],
        ):
            with self.subTest(invalid=invalid):
                self.artifacts[:] = invalid
                self.assertIsNone(activation.latest(TARGET))

    def test_reject_untrusted_workflow_run(self):
        run = self.responses["actions/runs/2"]
        for change in (
            dict(event="pull_request"),
            dict(event="pull_request_target"),
            dict(path=".github/workflows/other.yml"),
            dict(head_branch="topic"),
            dict(head_sha="d" * 40),
            dict(id=3),
        ):
            with self.subTest(change=change), patch.dict(run, change):
                self.assertIsNone(activation.latest(TARGET))

    def test_dispatch_must_have_a_revision_on_main(self):
        self.responses["actions/runs/2"]["event"] = "workflow_dispatch"
        head = "c" * 40
        self.responses["branches/main"]["commit"]["sha"] = head
        compare = f"compare/{SOURCE}...{head}?per_page=1&page=2"
        self.responses[compare] = {"merge_base_commit": {"sha": "e" * 40}}
        self.assertIsNone(activation.latest(TARGET))
        self.responses[compare] = {"merge_base_commit": {"sha": SOURCE}}
        self.assertEqual(activation.latest(TARGET), (2, 20))


class RefreshTest(unittest.TestCase):
    matrix = {
        "arch": ["x86_64", "aarch64"],
        "npu_hardware": ["a3", "950"],
        "cann_version": ["9.3.0", "9.2.0"],
        "include": [
            dict(cann_version="9.3.0", image_version="9.3.0.P250"),
            dict(cann_version="9.2.0", image_version="9.2.0"),
            dict(arch="x86_64", runner_arch="X64"),
            dict(arch="aarch64", runner_arch="ARM64"),
        ],
    }

    def setUp(self):
        self.targets = planner.targets(self.matrix)

    def test_release_targets_use_their_versioned_image(self):
        self.assertEqual(len(self.targets), 8)
        for target, row in self.targets.items():
            image = "9.3.0.P250" if row["cann"] == "9.3.0" else "9.2.0"
            self.assertEqual(row["image_version"], image)
            self.assertEqual(target, row["target"])
            self.assertEqual(target, f"{row['cann']}-{row['device']}-{row['host']}")

    def plan(self, missing=()):
        outputs = {}
        with (
            patch.dict(
                os.environ,
                EVENT_BEFORE=BEFORE,
                EVENT_AFTER=SOURCE,
                CACHE_ENABLED="true",
                PUBLISH_PROFILES="",
            ),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.matrix))),
            patch.object(
                planner, "needs_repair", side_effect=lambda name: name in missing
            ),
            patch.object(planner, "output", side_effect=outputs.__setitem__),
        ):
            planner.main()
        rows = json.loads(outputs["matrix"])["include"]
        self.assertEqual(outputs["has_targets"], "true" if rows else "false")
        return [row["target"] for row in rows]

    def test_manifest_can_outlive_cached_bundles(self):
        data = io.BytesIO()
        with planner.ZipFile(data, "w") as archive:
            archive.writestr("artifacts.json", json.dumps({"bundle_keys": ["a", "b"]}))
        with (
            patch.object(
                planner, "latest_artifacts", return_value=(2, 20, 21, False)
            ) as latest,
            patch.object(planner, "api", return_value=data.getvalue()),
            patch.object(planner, "available_bundles", return_value={"a"}) as keys,
        ):
            self.assertTrue(planner.needs_repair(TARGET))
            keys.return_value = {"a", "b"}
            self.assertFalse(planner.needs_repair(TARGET))
            latest.return_value = None
            self.assertTrue(planner.needs_repair(TARGET))

    def test_unrelated_push_bootstraps_only_missing_targets(self):
        with patch.object(planner, "git", return_value=b"README.md\0"):
            self.assertCountEqual(self.plan(self.targets), self.targets)
            self.assertEqual(self.plan({TARGET}), [TARGET])
            self.assertEqual(self.plan(), [])

    def test_profile_change_selects_both_consumers_of_the_affected_target(self):
        path = b"third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json"

        def snapshot(command, *args):
            if command in ("diff", "ls-tree"):
                return path + b"\0"
            if command == "cat-file" and args[0] == "blob":
                ops = ["old"] if args[1].startswith(BEFORE) else ["new"]
                return json.dumps(
                    {
                        "name": "sgl_ops_transformer_dsv4",
                        "ops": {"arch22": ["unchanged"], "arch35": ops},
                    }
                ).encode()
            self.assertEqual((command, *args), ("cat-file", "-e", BEFORE + "^{commit}"))

        with patch.object(planner, "git", side_effect=snapshot):
            self.assertCountEqual(self.plan(), ["9.2.0-950-aarch64", TARGET])

    def test_python_deps_profile_is_ignored_by_refresh_planner(self):
        head_profiles = planner.profiles("HEAD")
        self.assertTrue(head_profiles)
        for entries in head_profiles.values():
            self.assertTrue(all(builder != "python_deps" for builder, _ in entries))

        path = b"third_party/profiles/cann-9.2.0/python_deps.json"

        def snapshot(command, *args):
            if command in ("diff", "ls-tree"):
                return path + b"\0"
            if command == "cat-file" and args[0] == "blob":
                raise AssertionError("python_deps.json should not be read as an op")
            self.assertEqual((command, *args), ("cat-file", "-e", BEFORE + "^{commit}"))

        with patch.object(planner, "git", side_effect=snapshot):
            self.assertEqual(self.plan(), [])

    def test_missing_history_checks_all_but_invalid_revisions_are_rejected(self):
        names = sorted(self.targets)
        error = subprocess.CalledProcessError(1, "git")
        with patch.object(planner, "git", side_effect=error), patch("builtins.print"):
            self.assertEqual(planner.affected(names, BEFORE, SOURCE), names)
            with self.assertRaises(ValueError):
                planner.affected(names, "--invalid", SOURCE)


if __name__ == "__main__":
    unittest.main()
