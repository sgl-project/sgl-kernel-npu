"""Exercise cache target activation without repository credentials or a runner."""

import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[3] / ".github/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    activation = importlib.import_module("third_party_activation")
    planner = importlib.import_module("third_party_refresh_targets")

TARGET = "9.2.0-950-x86_64"
PR = "9.2.0-950"
SEED = "sha256:" + "1" * 64
LOCK = "sha256:" + "2" * 64
OTHER = "sha256:" + "3" * 64
IMAGE = "registry/name@" + "sha256:" + "a" * 64
SOURCE = "b" * 40


class ActivationTest(unittest.TestCase):
    def setUp(self):
        self.targets = {
            name: dict(image=IMAGE, lock=SEED, auto_refresh=True)
            for name in (TARGET, PR)
        }
        self.active = activation.updated_map(
            self.targets, {}, TARGET, IMAGE, SEED, LOCK, SOURCE
        )

    def test_manual_control_and_stale_overrides(self):
        for change in (
            dict(auto_refresh=False),
            dict(auto_refresh="true"),
            dict(image="other@" + SEED),
            dict(lock=OTHER),
            dict(lock=""),
        ):
            changed = {TARGET: dict(self.targets[TARGET], **change)}
            self.assertEqual(
                activation.active_targets(changed, json.dumps(self.active)), changed
            )
        for invalid in (
            "bad",
            "null",
            "[]",
            json.dumps({TARGET: {"image": IMAGE, "seed": SEED, "lock": "bad"}}),
        ):
            self.assertEqual(
                activation.active_targets(self.targets, invalid), self.targets
            )
        current = activation.active_targets(self.targets, json.dumps(self.active))
        self.assertEqual(current[TARGET]["lock"], LOCK)
        self.assertEqual(current[PR]["lock"], SEED)
        self.assertEqual(self.targets[TARGET]["lock"], SEED)

    def test_stale_run_cannot_replace_a_new_lock(self):
        for image, previous, candidate in (
            (IMAGE, SEED, OTHER),
            ("other@" + SEED, LOCK, OTHER),
            (IMAGE, LOCK, "invalid"),
        ):
            with self.assertRaises(ValueError):
                activation.updated_map(
                    self.targets,
                    self.active,
                    TARGET,
                    image,
                    previous,
                    candidate,
                    SOURCE,
                )
        result = activation.updated_map(
            self.targets, self.active, PR, IMAGE, SEED, OTHER, SOURCE
        )
        self.assertEqual(result[TARGET], self.active[TARGET])
        self.assertEqual(result[PR]["previous"], SEED)

    def invoke(self, script, action, **env):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output"
            path.touch()
            result = subprocess.run(
                [sys.executable, "-B", str(SCRIPTS / script), action],
                text=True,
                capture_output=True,
                env=dict(
                    os.environ,
                    GITHUB_OUTPUT=str(path),
                    SITE_CONFIG=json.dumps(self.targets),
                    ACTIVE_LOCKS=json.dumps(self.active),
                    **env,
                ),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return dict(line.split("=", 1) for line in path.read_text().splitlines())

    def test_profile_change_selects_both_consumers_of_the_affected_target(self):
        path = b"third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json"
        before = "a" * 40
        targets = [PR, TARGET, "9.2.0-a3", "9.3.0-950-x86_64"]

        def snapshot(command, *args):
            if command in ("diff", "ls-tree"):
                return path + b"\0"
            if command == "cat-file" and args[0] == "blob":
                ops = ["old"] if args[1].startswith(before) else ["new"]
                return json.dumps(
                    {"ops": {"arch22": ["unchanged"], "arch35": ops}}
                ).encode()
            self.assertEqual((command, *args), ("cat-file", "-e", before + "^{commit}"))

        with patch.object(planner, "git", side_effect=snapshot):
            self.assertEqual(planner.affected(targets, before, SOURCE), [PR, TARGET])

    def test_pr_and_release_use_their_own_active_locks(self):
        config = self.invoke("third_party_activation.py", "select", TARGET=TARGET)
        self.assertEqual(config["lock"], LOCK)
        self.assertEqual(config["profile"], "release")
        self.assertEqual(config["device"], "950")
        self.assertEqual(config["cann"], "9.2.0")
        self.assertEqual(config["arch"], "3510")
        release = self.invoke("third_party_cache_workflow.py", "release-targets")
        self.assertEqual(
            json.loads(release["targets"]), {TARGET: {"image": IMAGE, "lock": LOCK}}
        )
        self.active = activation.updated_map(
            self.targets, self.active, PR, IMAGE, SEED, OTHER, SOURCE
        )
        pr = self.invoke(
            "third_party_cache_workflow.py",
            "configure",
            CANN_VERSION="9.2.0",
            NPU_HARDWARE="950",
            RELEASE_ARCH="pr",
            REQUESTED_OPERATION="",
        )
        self.assertEqual(pr["lock"], OTHER)
        self.assertEqual(pr["profile"], "pr")

    def test_publisher_needs_current_main_and_current_settings(self):
        env = dict(
            GITHUB_REF="refs/heads/main",
            GITHUB_SHA=SOURCE,
            PINNED_IMAGE=IMAGE,
            PREVIOUS_LOCK=LOCK,
            CANDIDATE_LOCK=OTHER,
        )
        store = {activation.CONFIG: self.targets, activation.ACTIVE: self.active}
        writes = []

        def variable(name, data=None):
            if data is not None:
                writes.append(name)
                store[name] = data
            return store[name]

        with (
            patch.dict(os.environ, env),
            patch.object(planner, "git", return_value=SOURCE.encode()),
            patch.object(planner, "affected", return_value=[TARGET]) as affected,
            patch.object(activation, "variable", side_effect=variable),
            patch.object(activation, "cache_disabled", return_value=True) as disabled,
        ):
            with self.assertRaisesRegex(ValueError, "changed on main"):
                activation.promote(TARGET)
            affected.return_value = []
            with patch.dict(os.environ, GITHUB_REF="refs/pull/1/merge"):
                with self.assertRaisesRegex(ValueError, "Only main"):
                    activation.promote(TARGET)
            with patch.dict(os.environ, PREVIOUS_LOCK=SEED):
                with self.assertRaisesRegex(ValueError, "stale"):
                    activation.promote(TARGET)
            activation.promote(TARGET)
            disabled.assert_called_once()
            self.assertEqual(writes, [])
            disabled.return_value = False
            activation.promote(TARGET)
            self.assertEqual(writes, [activation.ACTIVE])
            self.assertEqual(store[activation.ACTIVE][TARGET]["lock"], OTHER)
            self.assertEqual(store[activation.CONFIG][TARGET]["lock"], SEED)

    def test_final_stop_switch_and_unavailable_api(self):
        with (
            patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo"),
            patch.object(subprocess, "check_output") as read,
        ):
            for value, expected in [("", False), ("false", False), ("TRUE\n", True)]:
                read.return_value = value
                self.assertEqual(activation.cache_disabled(), expected)
            self.assertIn("--paginate", read.call_args.args[0])
            read.side_effect = subprocess.CalledProcessError(1, "gh")
            with self.assertRaises(subprocess.CalledProcessError):
                activation.cache_disabled()

    def test_api_updates_only_named_variable_using_stdin(self):
        with (
            patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo"),
            patch.object(subprocess, "run") as run,
        ):
            activation.variable(activation.ACTIVE, self.active)
            self.assertEqual(
                run.call_args.args[0],
                [
                    "gh",
                    "api",
                    "repos/owner/repo/actions/variables/" + activation.ACTIVE,
                    "--method",
                    "PATCH",
                    "--input",
                    "-",
                ],
            )
            payload = json.loads(run.call_args.kwargs["input"])
            self.assertEqual(json.loads(payload["value"]), self.active)


if __name__ == "__main__":
    unittest.main()
