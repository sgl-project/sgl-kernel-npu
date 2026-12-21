"""Exercise the main-branch refresh filter with synthetic Git snapshots."""

import json
import os
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[3] / ".github/scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import third_party_refresh_targets as planner

OLD, NEW = "a" * 40, "b" * 40
PROFILE = "third_party/profiles/cann-9.2.0/ops_transformer.json"
RELEASE = [
    "-".join(p)
    for p in product(("9.2.0", "9.3.0"), ("950", "a3"), ("aarch64", "x86_64"))
]
ALL = sorted(RELEASE + ["9.2.0-950", "9.2.0-a3"])


class RefreshTargetTests(unittest.TestCase):
    def select(self, paths, before=None, after=None):
        trees = {OLD: before or {}, NEW: after or {}}

        def git(cmd, *args):
            if cmd == "diff":
                self.assertEqual(args[-3:], (OLD, NEW, "--"))
                return b"\0".join(map(os.fsencode, paths))
            if cmd == "ls-tree":
                return b"\0".join(map(os.fsencode, trees[args[-3]]))
            if cmd == "cat-file" and args[0] == "blob":
                ref, path = args[1].split(":", 1)
                return json.dumps(trees[ref][path]).encode()
            self.assertEqual((cmd, *args), ("cat-file", "-e", OLD + "^{commit}"))

        with patch.object(planner, "git", side_effect=git):
            return planner.affected(ALL, OLD, NEW)

    def test_whole_push_and_profile_scope(self):
        base = dict(commit=OLD, ops={"arch22": ["a"], "arch35": ["b"]})

        def select(change):
            return self.select(
                [PROFILE, "csrc/attention/kernel.cpp"],
                {PROFILE: base},
                {PROFILE: {**base, **change}},
            )

        self.assertEqual(select({"_comment": "note"}), [])
        self.assertEqual(
            select({"commit": NEW}), [n for n in ALL if n.startswith("9.2.")]
        )
        self.assertEqual(
            select({"additional_builds": [{"ops": {"arch22": ["c"]}}]}),
            [n for n in ALL if n.startswith("9.2.0-a3")],
        )
        self.assertEqual(
            select({"ops": {"arch22": ["a"]}}),
            [n for n in ALL if n.startswith("9.2.0-950")],
        )

    def test_recipes_and_new_or_removed_profile(self):
        profiles = {
            f"third_party/profiles/cann-{v}/cann_recipes_infer.json": {
                "ops": {"arch35": {"f": "kernel"}}
            }
            for v in ("9.2.0", "9.3.0")
        }
        expected = [n for n in ALL if "-950" in n]
        self.assertEqual(
            self.select(
                ["third_party/cann_recipes_infer/build.py"], profiles, profiles
            ),
            expected,
        )
        self.assertEqual(self.select(profiles, {}, profiles), expected)
        self.assertEqual(self.select(profiles, profiles, {}), expected)

    def test_multiple_versions_and_recipe_order(self):
        recipes = "third_party/profiles/cann-9.3.0/cann_recipes_infer.json"
        before = {
            PROFILE: {"ops": {"arch22": ["a"]}},
            recipes: {"ops": {"arch35": {"f": "k1", "g": "k2"}}},
        }
        after = {
            PROFILE: {"ops": {"arch22": ["b"]}},
            recipes: {"ops": {"arch35": {"g": "k2", "f": "k1"}}},
        }
        self.assertEqual(
            self.select(before, before, after),
            [n for n in ALL if n.startswith(("9.2.0-a3", "9.3.0-950"))],
        )

    def test_script_scope_and_non_inputs(self):
        self.assertEqual(self.select(["csrc/attention/compressor.cpp"]), [])
        self.assertEqual(self.select([planner.RELEASE_SHELL]), RELEASE)
        for path in planner.SHARED:
            self.assertEqual(self.select([path]), ALL)
        self.assertEqual(planner.affected(ALL, "0" * 40, NEW), ALL)
        with patch.object(
            planner, "git", side_effect=subprocess.CalledProcessError(1, "git")
        ):
            self.assertEqual(planner.affected(ALL, OLD, NEW), ALL)
        with self.assertRaises(ValueError):
            planner.affected(ALL, "--help", NEW)

    # site_config imports third_party_activation lazily when active locks are set.
    @patch.object(sys, "path", [SCRIPTS, *sys.path])
    def test_manual_only_explicitly_enabled_valid_targets(self):
        enabled = {
            "auto_refresh": True,
            "image": "registry/ci@sha256:" + "a" * 64,
            "lock": "sha256:" + "b" * 64,
        }
        targets = {
            "9.2.0-a3": enabled,
            "9.3.0-950-x86_64": enabled,
            "9.2.0-950": dict(enabled, auto_refresh="true"),
            "9.2.0-950-aarch64": dict(enabled, lock=""),
            "9.3.0-950": enabled,
            "9.1.0-a3": enabled,
        }
        for active in ("", "[]", "invalid"):
            with patch.dict(
                os.environ,
                SITE_CONFIG=json.dumps(targets),
                EVENT_BEFORE="",
                ACTIVE_LOCKS=active,
            ):
                with self.assertRaises(ValueError):
                    planner.main()
        for config, expected in [(targets, ["9.2.0-a3", "9.3.0-950-x86_64"]), ({}, [])]:
            out = {}
            with patch.dict(
                os.environ,
                SITE_CONFIG=json.dumps(config),
                EVENT_BEFORE="",
                ACTIVE_LOCKS="{}",
            ), patch.object(planner, "output", side_effect=out.__setitem__):
                planner.main()
            self.assertEqual(out["has_targets"], str(bool(expected)).lower())
            self.assertEqual(
                json.loads(out["matrix"]),
                {"include": [{"target": n} for n in expected]},
            )


if __name__ == "__main__":
    unittest.main()
