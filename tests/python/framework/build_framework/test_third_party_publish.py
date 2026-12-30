"""Check third-party publication planning, archive verification and OBS upload."""

import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / ".github/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    planner = importlib.import_module("third_party_refresh_targets")
    uploader = importlib.import_module("third_party_obs_upload")
SPEC = importlib.util.spec_from_file_location(
    "third_party_publish", ROOT / "scripts/third_party_publish.py"
)
# build_tools sits in the source tree next to the sgl_kernel_npu package, so the
# path is patched only while the module and its imports are loaded.
with patch.object(sys, "path", [str(ROOT / "python/sgl_kernel_npu"), *sys.path]):
    publish = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(publish)

BEFORE = "a" * 40
AFTER = "b" * 40
OPS_TRANSFORMER = "third_party/profiles/cann-9.2.0/ops_transformer.json"
RECIPES = "third_party/profiles/cann-9.2.0/cann_recipes_infer.json"
OTHER_SDK = "third_party/profiles/cann-9.3.0/ops_transformer.json"
PYTHON_DEPS = "third_party/profiles/cann-9.2.0/python_deps.json"
MAIN_UNIT = dict(
    name="sgl_ops_transformer",
    commit="1" * 40,
    ops={"arch22": ["op_a"], "arch35": ["op_a"]},
    commands=[["bash", "build.sh"]],
    has_aicpu=True,
    license="LICENSE",
)
EXTRA_UNIT = dict(
    name="sgl_ops_transformer_experimental",
    commit="2" * 40,
    ops={"arch22": ["op_b"], "arch35": ["op_b"]},
    commands=[["bash", "build.sh", "--experimental"]],
    has_aicpu=False,
)
RECIPES_UNIT = dict(
    name="sgl_cann_recipes_infer",
    commit="3" * 40,
    ops={"arch22": {}, "arch35": {"kv_compress_epilog_v2": "kv_compress_epilog_v2"}},
    commands=[["cmake"]],
    has_aicpu=False,
    license="LICENSE",
    builder="cann_recipes_infer",
)


def git_tree(profiles, extra_changed=()):
    """Answer the read-only git queries of the planner from a snapshot."""

    def run(command, *args):
        if command == "ls-tree":
            return b"".join(os.fsencode(path) + b"\0" for path in profiles[args[2]])
        if command == "cat-file" and args[0] == "-e":
            if args[1].split("^")[0] not in profiles:
                raise subprocess.CalledProcessError(1, "git")
            return b""
        if command == "cat-file" and args[0] == "blob":
            revision, path = args[1].split(":", 1)
            return json.dumps(profiles[revision][path]).encode()
        if command == "diff":
            before, after = [arg for arg in args if len(arg) == 40]
            if before not in profiles or after not in profiles:
                raise subprocess.CalledProcessError(128, "git")
            old, new = profiles[before], profiles[after]
            changed = {
                path
                for path in old.keys() | new.keys()
                if old.get(path) != new.get(path)
            }
            return b"".join(
                os.fsencode(path) + b"\0" for path in changed | set(extra_changed)
            )
        raise AssertionError((command, *args))

    return run


class PublishTargetsTest(unittest.TestCase):
    def test_import_leaves_sys_path_untouched(self):
        # A daily session collects this file before its NPU conftest imports the
        # installed wheel; an in-tree sgl_kernel_npu ahead of it has no library.
        # Assert on the patched list itself: sys.path is restored when the
        # context exits, so checking it afterwards cannot observe a mutation.
        patched = [str(ROOT / "python/sgl_kernel_npu"), *sys.path]
        expected = list(patched)
        with patch.object(sys, "path", patched):
            module = importlib.util.module_from_spec(SPEC)
            SPEC.loader.exec_module(module)
        self.assertEqual(patched, expected)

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
    ALL_TARGETS = {
        f"{sdk}-{board}-{host}"
        for sdk in ("9.2.0", "9.3.0")
        for board in ("a3", "950")
        for host in ("x86_64", "aarch64")
    }

    def setUp(self):
        self.profiles = {
            BEFORE: {
                OPS_TRANSFORMER: dict(MAIN_UNIT, additional_builds=[EXTRA_UNIT]),
                RECIPES: dict(RECIPES_UNIT),
                OTHER_SDK: dict(MAIN_UNIT),
                PYTHON_DEPS: {"torch": "2.8.0"},
            }
        }
        self.profiles[AFTER] = {
            path: json.loads(json.dumps(unit))
            for path, unit in self.profiles[BEFORE].items()
        }
        self.extra = set()

    def plan(self, before=BEFORE, event="push", profiles="", cache=False, repair=()):
        """Run the planner; return its rows keyed by target."""
        outputs = {}
        env = dict(
            EVENT_BEFORE=before,
            EVENT_AFTER=AFTER,
            EVENT_NAME=event,
            PUBLISH_PROFILES=profiles,
            CACHE_ENABLED="true" if cache else "false",
        )
        with (
            patch.dict(os.environ, env),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.matrix))),
            patch.object(
                planner, "git", side_effect=git_tree(self.profiles, self.extra)
            ),
            patch.object(planner, "output", side_effect=outputs.__setitem__),
            patch.object(
                planner, "needs_repair", side_effect=lambda name: name in repair
            ),
            patch("builtins.print"),
        ):
            planner.main()
        rows = json.loads(outputs["matrix"])["include"]
        self.assertEqual(outputs["has_targets"], "true" if rows else "false")
        publishing = [row for row in rows if row["publish_units"]]
        self.assertEqual(outputs["has_publish"], "true" if publishing else "false")
        return {row["target"]: row for row in rows}

    def units(self, **options):
        """Targets with something to publish, keyed by their unit list."""
        return {
            target: row["publish_units"]
            for target, row in self.plan(**options).items()
            if row["publish_units"]
        }

    def test_comment_only_change_publishes_nothing(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["_comment"] = "edited"
        self.profiles[AFTER][OPS_TRANSFORMER]["additional_builds"][0][
            "_comment"
        ] = "new"
        self.assertEqual(self.units(), {})

    def test_commit_change_republishes_only_that_unit(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["commit"] = "c" * 40
        self.assertEqual(
            self.units(),
            {
                target: "sgl_ops_transformer"
                for target in (
                    "9.2.0-a3-x86_64",
                    "9.2.0-a3-aarch64",
                    "9.2.0-950-x86_64",
                    "9.2.0-950-aarch64",
                )
            },
        )

    def test_additional_build_change_republishes_only_that_unit(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["additional_builds"][0]["commit"] = (
            "d" * 40
        )
        plan = self.units()
        self.assertEqual(set(plan.values()), {"sgl_ops_transformer_experimental"})
        self.assertEqual(len(plan), 4)

    def test_new_unit_in_a_profile_republishes_only_that_unit(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["additional_builds"].append(
            dict(EXTRA_UNIT, name="sgl_ops_transformer_dsv4", commit="f" * 40)
        )
        plan = self.units()
        self.assertEqual(set(plan.values()), {"sgl_ops_transformer_dsv4"})
        self.assertEqual(len(plan), 4)

    def test_field_inherited_by_additional_builds_republishes_both(self):
        # EXTRA_UNIT does not override license, so the base change reaches it.
        self.profiles[AFTER][OPS_TRANSFORMER]["license"] = "LICENSE-NEW"
        self.assertEqual(
            set(self.units().values()),
            {"sgl_ops_transformer,sgl_ops_transformer_experimental"},
        )

    def test_operator_change_republishes_the_same_archive_name(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["ops"]["arch35"] = ["op_a", "op_c"]
        self.assertEqual(
            self.units(),
            {
                "9.2.0-950-x86_64": "sgl_ops_transformer",
                "9.2.0-950-aarch64": "sgl_ops_transformer",
            },
        )

    def test_units_without_operators_for_a_board_skip_that_board(self):
        self.profiles[AFTER][RECIPES]["commit"] = "e" * 40
        self.assertEqual(
            self.units(),
            {
                "9.2.0-950-x86_64": "sgl_cann_recipes_infer",
                "9.2.0-950-aarch64": "sgl_cann_recipes_infer",
            },
        )

    def test_two_changed_files_share_one_build_per_target(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["commit"] = "c" * 40
        self.profiles[AFTER][RECIPES]["commit"] = "e" * 40
        plan = self.units()
        self.assertEqual(
            plan["9.2.0-950-aarch64"],
            "sgl_cann_recipes_infer,sgl_ops_transformer",
        )
        self.assertEqual(plan["9.2.0-a3-x86_64"], "sgl_ops_transformer")
        self.assertEqual(len(plan), 4)

    def test_missing_history_publishes_every_unit(self):
        plan = self.units(before="0" * 40)
        self.assertEqual(len(plan), 8)
        self.assertEqual(
            plan["9.2.0-950-x86_64"],
            "sgl_cann_recipes_infer,sgl_ops_transformer,sgl_ops_transformer_experimental",
        )
        self.assertEqual(plan["9.3.0-a3-aarch64"], "sgl_ops_transformer")

    def test_unknown_previous_revision_also_publishes_every_unit(self):
        self.assertEqual(len(self.units(before="f" * 40)), 8)

    def test_invalid_revision_is_rejected(self):
        with self.assertRaises(ValueError):
            self.units(before="main")

    def test_dispatch_filters_by_builder_name(self):
        plan = self.units(
            before="", event="workflow_dispatch", profiles="ops_transformer"
        )
        self.assertEqual(len(plan), 8)
        self.assertEqual(
            set(plan.values()),
            {
                "sgl_ops_transformer,sgl_ops_transformer_experimental",
                "sgl_ops_transformer",
            },
        )

    def test_dispatch_selects_a_single_unit(self):
        # A unit name selects that unit alone, even though the experimental
        # unit shares its builder.
        plan = self.units(
            before="", event="workflow_dispatch", profiles="sgl_ops_transformer"
        )
        self.assertEqual(set(plan), self.ALL_TARGETS)
        self.assertEqual(set(plan.values()), {"sgl_ops_transformer"})

    def test_dispatch_combines_units_with_commas(self):
        plan = self.units(
            before="",
            event="workflow_dispatch",
            profiles="sgl_ops_transformer_experimental, sgl_cann_recipes_infer",
        )
        self.assertEqual(
            plan,
            {
                "9.2.0-a3-x86_64": "sgl_ops_transformer_experimental",
                "9.2.0-a3-aarch64": "sgl_ops_transformer_experimental",
                "9.2.0-950-x86_64": "sgl_cann_recipes_infer,sgl_ops_transformer_experimental",
                "9.2.0-950-aarch64": "sgl_cann_recipes_infer,sgl_ops_transformer_experimental",
            },
        )

    def test_dispatch_rejects_unknown_names(self):
        with self.assertRaisesRegex(ValueError, "sgl_ops_transformer_dsv3"):
            self.units(
                before="",
                event="workflow_dispatch",
                profiles="sgl_ops_transformer_dsv3",
            )

    def test_dispatch_can_bootstrap_every_profile(self):
        plan = self.units(before="", event="workflow_dispatch")
        self.assertEqual(len(plan), 8)
        self.assertIn("sgl_cann_recipes_infer", plan["9.2.0-950-aarch64"])

    def test_builder_script_change_republishes_that_builders_units(self):
        self.extra = {"third_party/ops_transformer/build.py"}
        plan = self.units()
        self.assertEqual(set(plan), self.ALL_TARGETS)
        self.assertEqual(
            plan["9.2.0-a3-x86_64"],
            "sgl_ops_transformer,sgl_ops_transformer_experimental",
        )
        self.assertEqual(plan["9.3.0-950-aarch64"], "sgl_ops_transformer")

    def test_shared_toolchain_change_republishes_every_unit(self):
        self.extra = {".github/scripts/release_kernel.sh"}
        plan = self.units()
        self.assertEqual(set(plan), self.ALL_TARGETS)
        self.assertEqual(
            plan["9.2.0-950-x86_64"],
            "sgl_cann_recipes_infer,sgl_ops_transformer,sgl_ops_transformer_experimental",
        )

    def test_packaging_code_change_republishes_every_unit(self):
        # The archive name does not change with the packager, so its output
        # under the old name must not be left in place.
        for path in (
            "python/sgl_kernel_npu/build_tools/third_party_package.py",
            "scripts/third_party_publish.py",
        ):
            with self.subTest(path=path):
                self.extra = {path}
                plan = self.units()
                self.assertEqual(set(plan), self.ALL_TARGETS)
                self.assertEqual(
                    plan["9.2.0-950-x86_64"],
                    "sgl_cann_recipes_infer,sgl_ops_transformer,sgl_ops_transformer_experimental",
                )

    def test_cache_plumbing_change_does_not_republish(self):
        # These shared files decide which CI cache entries are rebuilt, not
        # what an archive contains.
        for path in (
            "scripts/third_party_ci_cache.py",
            ".github/scripts/third_party_cache_workflow.py",
            ".github/workflows/build_and_release.yml",
        ):
            with self.subTest(path=path):
                self.extra = {path}
                self.assertEqual(self.units(), {})

    def test_every_shared_file_is_classified_for_publication(self):
        # A new SHARED entry has to be either listed as archive-relevant in
        # PUBLISH_SHARED or added to the plumbing list above.
        self.assertEqual(
            planner.SHARED - planner.PUBLISH_SHARED,
            {
                "scripts/third_party_ci_cache.py",
                ".github/scripts/third_party_cache_workflow.py",
                ".github/workflows/build_and_release.yml",
            },
        )

    def test_profile_changes_selecting_every_target_stay_filtered(self):
        # Both CANN versions change, so every target is affected; the recipes
        # profile did not change and must not be republished.
        self.profiles[AFTER][OPS_TRANSFORMER]["commit"] = "c" * 40
        self.profiles[AFTER][OTHER_SDK]["commit"] = "d" * 40
        plan = self.units()
        self.assertEqual(set(plan), self.ALL_TARGETS)
        self.assertEqual(set(plan.values()), {"sgl_ops_transformer"})
        self.assertNotIn("sgl_cann_recipes_infer", plan["9.2.0-950-x86_64"])

    def test_python_dependency_profiles_are_not_units(self):
        self.profiles[AFTER][PYTHON_DEPS] = {"torch": "2.9.0"}
        self.assertEqual(self.units(), {})

    def test_cache_refresh_alone_builds_without_publishing(self):
        rows = self.plan(cache=True, repair={"9.2.0-950-x86_64"})
        self.assertEqual(list(rows), ["9.2.0-950-x86_64"])
        self.assertTrue(rows["9.2.0-950-x86_64"]["refresh"])
        self.assertEqual(rows["9.2.0-950-x86_64"]["publish_units"], "")

    def test_cache_and_publication_share_one_build(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["commit"] = "c" * 40
        rows = self.plan(cache=True, repair=set(self.ALL_TARGETS))
        self.assertEqual(set(rows), self.ALL_TARGETS)
        self.assertTrue(all(row["refresh"] for row in rows.values()))
        self.assertEqual(
            {row["publish_units"] for row in rows.values() if row["publish_units"]},
            {"sgl_ops_transformer"},
        )
        self.assertEqual(len([row for row in rows.values() if row["publish_units"]]), 4)

    def test_cache_disabled_never_queries_the_cache(self):
        self.profiles[AFTER][OPS_TRANSFORMER]["commit"] = "c" * 40
        with patch.object(planner, "needs_repair", side_effect=AssertionError("API")):
            rows = self.plan()
        self.assertEqual(len(rows), 4)
        self.assertFalse(any(row["refresh"] for row in rows.values()))


class ArchiveVerificationTest(unittest.TestCase):
    item = dict(
        MAIN_UNIT,
        cann_version="9.2.0",
        arch_version="2201",
        python_bindings=True,
    )

    def build(self, root, *, license=True):
        vendor = root / "installed/vendors/vendor_sgl_ops_transformer"
        (vendor / "op_api/lib").mkdir(parents=True)
        (vendor / "op_api/lib/libcust_opapi.so").write_bytes(b"lib")
        if license:
            (root / "LICENSE").write_text("MIT")
        (root / "dist").mkdir()
        (root / "dist/sgl_ops_transformer-1.0-py3-none-any.whl").write_bytes(b"wheel")
        return dict(
            config=self.item,
            vendor=vendor,
            wheel=root / "dist/x.whl",
            license=root / "LICENSE",
        )

    def test_packaged_archive_passes_the_consumer_layout_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.build(root)
            (archive,) = publish.package_dependencies(
                [result], "Ascend910", root / "out"
            )
            self.assertEqual(
                archive.name,
                publish.artifact_stem(self.item, "Ascend910") + ".zip",
            )
            with patch("builtins.print"):
                publish.verify(archive, self.item)

    def test_missing_license_or_wheel_is_rejected(self):
        for drop in ("LICENSE", "dist/sgl_ops_transformer-1.0-py3-none-any.whl"):
            with self.subTest(drop=drop), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (archive,) = publish.package_dependencies(
                    [self.build(root)], "Ascend910", root / "out"
                )
                with zipfile.ZipFile(archive) as source:
                    members = {
                        name: source.read(name)
                        for name in source.namelist()
                        if Path(name).name != Path(drop).name
                    }
                with zipfile.ZipFile(archive, "w") as target:
                    for name, data in members.items():
                        target.writestr(name, data)
                with self.assertRaises(RuntimeError):
                    publish.verify(archive, self.item)


class ObsUploadTest(unittest.TestCase):
    names = [
        f"sgl_ops_transformer-{'1' * 40}_cann-9.2.0_Ascend910_aarch64.zip",
        f"sgl_ops_transformer-{'1' * 40}_cann-9.3.0-beta.2_Ascend950_x86_64.zip",
    ]

    class Client:
        def __init__(self, status=200):
            self.status, self.keys = status, []

        def putFile(self, bucket, key, path):
            self.keys.append((bucket, key))
            return SimpleNamespace(
                status=self.status, errorCode="AccessDenied", errorMessage="denied"
            )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        for name in self.names:
            (self.directory / name).write_bytes(b"zip")

    def test_every_archive_is_uploaded_under_the_prefix(self):
        client = self.Client()
        keys = uploader.upload(client, "sglang", "sgl-kernel-npu/", self.directory)
        self.assertEqual(
            client.keys,
            [("sglang", "sgl-kernel-npu/" + name) for name in self.names],
        )
        self.assertEqual(len(keys), 2)

    def test_empty_prefix_does_not_add_a_leading_slash(self):
        client = self.Client()
        uploader.upload(client, "sglang", "", self.directory)
        self.assertEqual(client.keys, [("sglang", name) for name in self.names])

    def test_unexpected_names_fail_before_any_upload(self):
        for name in (
            "README.zip",
            "sgl_ops_transformer-abc_cann-9.2.0_Ascend910_aarch64.zip",
        ):
            with self.subTest(name=name):
                (self.directory / name).write_bytes(b"zip")
                client = self.Client()
                with self.assertRaises(ValueError):
                    uploader.upload(client, "sglang", "sgl-kernel-npu", self.directory)
                self.assertEqual(client.keys, [])
                (self.directory / name).unlink()

    def test_empty_directory_and_failed_upload_are_errors(self):
        empty = self.directory / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            uploader.archives(empty)
        with self.assertRaises(RuntimeError):
            uploader.upload(self.Client(status=403), "sglang", "", self.directory)


if __name__ == "__main__":
    unittest.main()
