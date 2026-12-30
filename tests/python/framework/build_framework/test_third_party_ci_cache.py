"""Exercise the shared cache CLI without a CANN compiler, device or external store."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[4]
TEST_FILE = Path(__file__).resolve()
SCRIPT = Path("scripts/third_party_ci_cache.py")
REGULAR = "sgl_ops_transformer"
EXPERIMENTAL = "sgl_ops_transformer_experimental"
ENV_ID = "sha256:" + "1" * 64
OTHER = "sha256:" + "3" * 64


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def make_artifacts(root, item, digest):
    unit = root / (item["name"] + "-" + digest[:12])
    vendor = unit / "installed/vendors" / item["vendor_name"]
    library = vendor / "op_api/lib/libcust_opapi.so"
    write(library, "synthetic library")
    library.with_name("alias.so").symlink_to(library.name)
    kernels = vendor / "op_impl/ai_core/tbe/kernel"
    recipes = item["builder"] == "cann_recipes_infer"
    ops = item["kernel_ops"].split(";") if recipes else item["ops"]
    for op in ops:
        write(kernels / "config" / item["soc"] / (op + ".json"), "{}")
        kernel = kernels / item["soc"] / op / "fixture.o"
        write(kernel, "synthetic device binary")
        write(kernel.with_suffix(".json"), "{}")
    if item["has_aicpu"]:
        cpu = vendor / "op_impl/cpu"
        declaration = {ops[0]: {"opInfo": {"kernelSo": "libfixture.so"}}}
        write(cpu / "config/op.json", json.dumps(declaration))
        write(cpu / "libfixture.so", "synthetic CPU binary")
    license_path = unit / "source" / item["license"]
    write(license_path, "fixture license")
    write(unit / "source/build_out/unused.run", "excluded from the cache")
    artifacts = {"vendor": vendor, "license": license_path}
    if item.get("python_bindings", True):
        folder = "ops/ascendc/torch_ops_extension" if recipes else "torch_extension"
        wheel = unit / "source" / folder / "dist/fixture.whl"
        wheel.parent.mkdir(parents=True)
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("cann_ops_transformer/__init__.py", "")
        artifacts["wheel"] = wheel
    return artifacts


def native_cache(action, root, arch, jobs, names):
    """Seed or query records with the *calling checkout's* real cache functions."""
    checkout = Path.cwd()
    sys.path[:0] = [str(checkout / "python/sgl_kernel_npu"), str(checkout)]
    from build_tools import third_party as tp

    root = Path(root)
    hits = {}
    plan = tp.resolve_plan(tp.detect_cann_version(), arch, int(jobs))
    for item in plan:
        if names and item["name"] not in names:
            continue
        digest, inputs = tp.build_fingerprint(item)
        path = root / "cache" / (digest + ".json")
        if action == "seed":
            artifacts = make_artifacts(root, item, digest)
            record = {
                "fingerprint": digest,
                "inputs": inputs,
                "artifacts": {
                    k: v.relative_to(root).as_posix() for k, v in artifacts.items()
                },
                "hashes": tp._artifact_hashes(dict(artifacts, config=item), root),
            }
            write(path, json.dumps(record))
        hit = tp._load_cached(path, root, item, digest)
        hits[item["name"]] = hit is not None
    print(json.dumps(hits))


@unittest.skipUnless(os.name == "posix", "cache transfer uses POSIX locks and links")
class ThirdPartyCICacheTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.sdk = self.base / "sdk"
        self.store = self.base / "shared"
        write(self.sdk / "version.cfg", "version=9.1.0\n")
        self.environment = dict(os.environ, ASCEND_HOME_PATH=str(self.sdk))
        self.producer = self.checkout("producer")
        self.consumer = self.checkout("consumer")

    def checkout(self, name):
        root = self.base / name
        (root / "scripts").mkdir(parents=True)
        shutil.copy2(PROJECT / SCRIPT, root / SCRIPT)
        shutil.copytree(
            PROJECT / "python/sgl_kernel_npu/build_tools",
            root / "python/sgl_kernel_npu/build_tools",
        )
        for entry in ("profiles", "ops_transformer", "cann_recipes_infer"):
            shutil.copytree(
                PROJECT / "third_party" / entry, root / "third_party" / entry
            )
        for filename in ("__init__.py", "opapi.py"):
            shutil.copy2(PROJECT / "third_party" / filename, root / "third_party")
        return root

    def run_python(self, checkout, *args, expected_error=None):
        result = subprocess.run(
            [sys.executable, "-B", *args],
            cwd=checkout,
            env=self.environment,
            capture_output=True,
            text=True,
        )
        if expected_error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(expected_error, result.stderr)
            return None
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def cli(
        self,
        checkout,
        operation,
        *extra,
        arch="2201",
        jobs=16,
        env_id=ENV_ID,
        lock_id=None,
        expected_error=None,
    ):
        options = [
            "--arch-version",
            arch,
            "--jobs",
            str(jobs),
            "--environment-id",
            env_id,
            "--dependency-lock-id",
            lock_id or self.lock_id(),
            "--artifact-lock",
            str(self.lock),
            "--store",
            str(self.store),
        ]
        result = self.run_python(
            checkout,
            str(SCRIPT),
            operation,
            *options,
            *extra,
            expected_error=expected_error,
        )
        if result is not None:
            return {unit["name"]: unit for unit in result["units"]}

    def lock_id(self):
        return "sha256:" + hashlib.sha256(self.lock.read_bytes()).hexdigest()

    def native(self, checkout, action, *names, arch="2201", jobs=16):
        return self.run_python(
            checkout,
            str(TEST_FILE),
            "--native-fixture",
            action,
            str(checkout / "build/third_party"),
            arch,
            str(jobs),
            *names,
        )

    def seed_and_lock(self, *names, arch="2201", jobs=16):
        seeded = self.native(self.producer, "seed", *names, arch=arch, jobs=jobs)
        self.assertTrue(seeded)
        self.assertTrue(all(seeded.values()))
        self.make_lock(self.producer, *names, arch=arch, jobs=jobs)
        return set(seeded)

    def make_lock(self, checkout, *names, arch, jobs):
        self.lock = self.base / f"lock-{len(list(self.base.glob('lock-*')))}.json"
        select = [s for name in names for s in ("--unit", name)]
        summary = self.run_python(
            checkout,
            str(SCRIPT),
            "lock",
            "--arch-version",
            arch,
            "--jobs",
            str(jobs),
            "--environment-id",
            ENV_ID,
            "--artifact-lock",
            str(self.lock),
            *select,
        )
        self.assertEqual(summary["dependency_lock_id"], self.lock_id())

    def test_keys_follow_inputs_across_profiles_and_two_workspaces(self):
        all_keys = set()
        for sdk, arch in product(("9.1.0", "9.2.0", "9.3.0"), ("2201", "3510")):
            write(self.sdk / "version.cfg", f"version={sdk}\n")
            with self.subTest(sdk=sdk, arch=arch):
                planned = self.seed_and_lock(arch=arch)
                left = self.cli(self.producer, "keys", arch=arch)
                right = self.cli(self.consumer, "keys", arch=arch, jobs=32)
                self.assertEqual(set(left), planned)
                self.assertEqual(set(right), planned)
                for name, unit in left.items():
                    self.assertEqual(unit["key"], right[name]["key"])
                    self.assertNotEqual(
                        unit["local_fingerprint"], right[name]["local_fingerprint"]
                    )
                    self.assertNotIn(unit["key"], all_keys)
                    all_keys.add(unit["key"])
        for change in ({"arch": "2201"}, {"arch": "3510", "env_id": OTHER}):
            with self.subTest(change=change):
                seen = self.cli(self.consumer, "keys", jobs=32, **change)[REGULAR]
                self.assertEqual(seen["status"], "miss")
                self.assertNotIn("key", seen)
        adapter = self.consumer / "third_party/ops_transformer/build.py"
        with adapter.open("a") as stream:
            stream.write("\n# changed adapter content\n")
        seen = self.cli(self.consumer, "keys", arch="3510")[REGULAR]
        self.assertEqual(seen["status"], "miss")

    def test_job_counts_share_approved_objects_but_keep_local_records_exact(self):
        write(self.sdk / "version.cfg", "version=9.2.0\n")
        for source_jobs, dest_jobs in ((16, 32), (32, 16)):
            with self.subTest(source_jobs=source_jobs, dest_jobs=dest_jobs):
                source = dict(arch="3510", jobs=source_jobs)
                dest = dict(arch="3510", jobs=dest_jobs)
                planned = self.seed_and_lock(**source)
                lock_id = self.lock_id()
                expected = json.loads(self.lock.read_text())["build_environment_sha256"]
                self.store = self.base / f"seed-{source_jobs}"
                exported = self.cli(self.producer, "export", **source)
                consumer = self.checkout(f"consumer-{dest_jobs}")
                restored = self.cli(consumer, "restore", **dest)
                self.assertEqual(set(exported), planned)
                self.assertEqual(set(restored), planned)
                for name, unit in restored.items():
                    self.assertEqual(unit["status"], "restored")
                    self.assertEqual(unit["key"], exported[name]["key"])
                    self.assertEqual(unit["build_environment_sha256"], expected)
                self.assertTrue(all(self.native(consumer, "read", **dest).values()))
                self.assertFalse(any(self.native(consumer, "read", **source).values()))

                # A refresh may combine old approved records with newly built units.
                self.make_lock(consumer, **dest)
                self.assertEqual(self.lock_id(), lock_id)
                original = self.store
                self.store = self.base / f"reexport-{dest_jobs}"
                for name, unit in self.cli(consumer, "export", **dest).items():
                    self.assertEqual(unit["status"], "exported")
                    self.assertEqual(unit["key"], exported[name]["key"])
                    path = Path(unit["key"]) / "producer.json"
                    self.assertEqual(
                        (original / path).read_bytes(), (self.store / path).read_bytes()
                    )

    def test_shared_restore_ignores_install_paths_and_packaging_tools(self):
        write(self.sdk / "version.cfg", "version=9.2.0\n")
        target = dict(arch="3510", jobs=16)
        planned = self.seed_and_lock(**target)
        self.cli(self.producer, "export", **target)
        moved = shutil.copytree(self.sdk, self.base / "relocated-sdk")
        python = self.base / "python3"
        python.symlink_to(sys.executable)
        packages = self.base / "packages"

        def package(name):
            path = packages / f"{name}-9999.dist-info/METADATA"
            write(path, f"Name: {name}\nVersion: 9999\n")

        package("wheel")
        package("setuptools")
        self.environment.update(
            ASCEND_HOME_PATH=str(moved),
            PATH=os.environ["PATH"] + os.pathsep + "/unused",
            PYTHONPATH=str(packages),
        )
        with mock.patch.object(sys, "executable", str(python)):
            restored = self.cli(self.consumer, "restore", **target)
            self.assertEqual(set(restored), planned)
            self.assertTrue(all(u["status"] == "restored" for u in restored.values()))
            self.assertTrue(all(self.native(self.consumer, "read", **target).values()))
            old_id = self.lock_id()
            self.make_lock(self.consumer, **target)
            self.assertEqual(self.lock_id(), old_id)

        # The local v1 fingerprint still refers to the exact interpreter path.
        current = self.native(self.consumer, "read", **target)
        self.assertFalse(current["sgl_cann_recipes_infer"])

        # Same release number, different CANN build.
        metadata = moved / "compiler/version.info"
        write(metadata, "build=changed")
        keys = self.cli(self.consumer, "keys", **target)
        self.assertTrue(all(u["status"] == "miss" for u in keys.values()))
        metadata.unlink()
        package("torch_npu")
        keys = self.cli(self.consumer, "keys", **target)
        self.assertTrue(all(u["status"] == "miss" for u in keys.values()))

    def test_publisher_requires_an_exact_local_record(self):
        self.seed_and_lock(REGULAR)
        # Same shared key, but no local build or verified restore in this checkout.
        shutil.copytree(self.producer / "build", self.consumer / "build", symlinks=True)
        row = self.cli(self.consumer, "export", "--unit", REGULAR)[REGULAR]
        self.assertEqual(row["status"], "miss")
        self.assertIn("key", row)
        self.assertFalse((self.store / row["key"]).exists())

        self.cli(self.producer, "export")
        self.cli(self.consumer, "restore")
        self.cli(
            self.consumer,
            "lock",
            "--unit",
            REGULAR,
            env_id=OTHER,
            expected_error="refusing to relabel",
        )

    def test_non_scheduling_arguments_still_change_the_key(self):
        write(self.sdk / "version.cfg", "version=9.2.0\n")
        self.seed_and_lock(arch="3510")
        profiles = self.consumer / "third_party/profiles/cann-9.2.0"
        path = profiles / "ops_transformer.json"
        cfg = json.loads(path.read_text())
        cfg["commands"][0].insert(3, "--experimental")
        cfg["additional_builds"][0]["commands"][1].append("-j32")
        write(path, json.dumps(cfg))
        path = profiles / "cann_recipes_infer.json"
        cfg = json.loads(path.read_text())
        cfg["commands"][1][-1] = "16"  # Does not match this consumer's MAX_JOBS.
        write(path, json.dumps(cfg))
        units = self.cli(self.consumer, "keys", arch="3510", jobs=32)
        for name in (REGULAR, EXPERIMENTAL, "sgl_cann_recipes_infer"):
            self.assertEqual(units[name]["status"], "miss")
            self.assertIn("recipe", units[name]["reason"])
        self.assertEqual(units["sgl_ops_transformer_dsv4"]["status"], "key")
        # A profile choosing a different interpreter is not a runner relocation.
        cfg["commands"][1][-1] = "{jobs}"
        write(path, json.dumps(cfg).replace("{python}", "/custom/python3"))
        units = self.cli(self.consumer, "keys", arch="3510", jobs=32)
        self.assertEqual(units["sgl_cann_recipes_infer"]["status"], "miss")

    def test_foreign_host_and_pre_normalization_lock_are_misses(self):
        self.seed_and_lock(REGULAR)
        lock = json.loads(self.lock.read_text())
        (entry,) = lock["units"]
        with mock.patch.dict(entry, machine="other-cpu"):
            write(self.lock, json.dumps(lock))
        seen = self.cli(self.consumer, "keys", jobs=32)[REGULAR]
        self.assertIn("host CPU", seen["reason"])

        # Even matching unit selectors cannot make a legacy lock safe to refresh.
        del lock["build_environment_sha256"]
        write(self.lock, json.dumps(lock))
        for jobs in (16, 32):
            seen = self.cli(self.consumer, "restore", jobs=jobs)[REGULAR]
            self.assertEqual(seen["status"], "miss")
            self.assertNotIn("key", seen)
            self.assertIn("legacy lock", seen["reason"])

    def test_release_cache_diagnoses_environment_and_single_recipe_changes(self):
        write(self.sdk / "version.cfg", "version=9.2.0\n")
        target = dict(arch="3510", jobs=32)
        planned = self.seed_and_lock(**target)
        expected_env = json.loads(self.lock.read_text())["build_environment_sha256"]
        units = self.cli(self.consumer, "keys", **target, env_id=OTHER)
        self.assertEqual(set(units), planned)
        for unit in units.values():
            self.assertEqual(unit["status"], "miss")
            self.assertIn("Torch ABI", unit["reason"])
            self.assertNotEqual(unit["build_environment_sha256"], expected_env)

        path = (
            self.consumer / "third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json"
        )
        config = json.loads(path.read_text())
        config["commit"] = "a" * 40
        write(path, json.dumps(config))
        units = self.cli(self.consumer, "keys", **target)
        hits = {name for name, row in units.items() if row["status"] == "key"}
        self.assertEqual(hits, planned - {config["name"]})
        self.assertIn("recipe", units[config["name"]]["reason"])
        self.assertEqual(
            {u["build_environment_sha256"] for u in units.values()}, {expected_env}
        )
        with mock.patch.dict(self.environment, CXXFLAGS="-DTEST_ENV_DRIFT=1"):
            changed = self.cli(self.consumer, "keys", **target)
            self.assertNotEqual(
                changed[config["name"]]["build_environment_sha256"], expected_env
            )
            self.assertTrue(all(u["status"] == "miss" for u in changed.values()))
        self.cli(self.producer, "export", **target)
        restored = self.cli(self.consumer, "restore", **target)
        expected = {name: name != config["name"] for name in units}
        self.assertEqual(
            {n: u["status"] == "restored" for n, u in restored.items()}, expected
        )
        self.assertEqual(self.native(self.consumer, "read", **target), expected)

    def test_minimal_objects_local_hits_and_per_unit_fallback(self):
        names = (REGULAR, EXPERIMENTAL)
        self.seed_and_lock(*names)
        self.assertEqual(self.cli(self.consumer, "restore")[REGULAR]["status"], "miss")
        self.assertEqual(
            self.cli(self.producer, "restore")[REGULAR]["status"], "local-preserved"
        )
        exported = self.cli(self.producer, "export")
        for name in names:
            self.assertEqual(exported[name]["status"], "exported")
            obj = self.store / exported[name]["key"]
            self.assertFalse(list(obj.rglob("*.run")))
            self.assertEqual(len(list(obj.rglob("*.whl"))), int(name == REGULAR))
        self.assertEqual(exported["sgl_cann_recipes_infer"]["status"], "miss")
        shutil.rmtree(self.producer / "build")
        found = self.cli(self.consumer, "restore")
        for name in names:
            self.assertEqual(found[name]["status"], "restored")
        self.assertEqual(
            self.native(self.consumer, "read", *names), dict.fromkeys(names, True)
        )
        self.assertEqual(
            self.cli(self.consumer, "restore")[REGULAR]["status"], "local-hit"
        )
        aliases = list((self.consumer / "build/third_party").rglob("alias.so"))
        self.assertEqual(len(aliases), 2)
        self.assertTrue(all(path.is_symlink() for path in aliases))

        fresh = self.checkout("fresh-consumer")
        obj = self.store / exported[EXPERIMENTAL]["key"]
        (license_path,) = (obj / "payload").rglob("LICENSE")
        license_path.write_text("altered after export")
        # Keep the object's own transport hash consistent; the trusted artifact lock
        # is independent of that object and must continue to detect the change.
        metadata = obj / "producer.json"
        producer = json.loads(metadata.read_text())
        record = producer["record"]
        record["hashes"][record["artifacts"]["license"]] = hashlib.sha256(
            license_path.read_bytes()
        ).hexdigest()
        metadata.write_text(json.dumps(producer))
        partly_restored = self.cli(fresh, "restore")
        self.assertEqual(partly_restored[REGULAR]["status"], "restored")
        self.assertEqual(partly_restored[EXPERIMENTAL]["status"], "miss")
        mixed = {REGULAR: True, EXPERIMENTAL: False}
        self.assertEqual(self.native(fresh, "read", *names), mixed)

        # A valid lock with new material for just one unit must not invalidate
        # the unaffected unit. setup.py must no longer hit the old v1 record.
        lock = json.loads(self.lock.read_text())
        entry = next(e for e in lock["units"] if e["name"] == EXPERIMENTAL)
        entry["content_sha256"] = "f" * 64
        self.lock.write_text(json.dumps(lock))
        changed = self.cli(self.consumer, "restore")
        self.assertEqual(changed[REGULAR]["status"], "local-hit")
        self.assertEqual(changed[EXPERIMENTAL]["status"], "miss")
        self.assertEqual(self.native(self.consumer, "read", *names), mixed)

    def test_workflow_bundles_restore_modes_and_fall_back_per_unit(self):
        write(self.sdk / "version.cfg", "version=9.2.0\n")
        planned = self.native(self.producer, "seed", arch="3510")
        vendor_library = next((self.producer / "build").rglob("libcust_opapi.so"))
        vendor_library.chmod(0o444)
        vendor_library.parent.chmod(0o550)
        relative_mode_path = vendor_library.relative_to(
            next(d for d in vendor_library.parents if d.name.startswith("vendor_"))
        )
        vendor_name = next(
            d.name for d in vendor_library.parents if d.name.startswith("vendor_")
        )
        tool = PROJECT / ".github/scripts/third_party_cache_workflow.py"

        def workflow(checkout, area, command, **env):
            result = subprocess.run(
                [sys.executable, "-B", str(tool), command],
                cwd=checkout,
                text=True,
                capture_output=True,
                env=dict(
                    self.environment,
                    ARCH_VERSION="3510",
                    CANN_VERSION="9.2.0",
                    BUILD_ENV_ID=ENV_ID,
                    GITHUB_WORKSPACE=str(area),
                    GITHUB_OUTPUT=str(area / "outputs"),
                    **env,
                ),
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

        seed = self.base / "seed-job"
        transfer = seed / ".third-party-ci"
        (transfer / "bundles").mkdir(parents=True)
        self.make_lock(self.producer, arch="3510", jobs=16)
        self.store = transfer / "objects"
        for unit in self.cli(self.producer, "export", arch="3510").values():
            key = unit["key"]
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(tool.with_name("third_party_cache_bundle.py")),
                    "pack",
                    str(self.store / key),
                    str(transfer / "bundles" / (key + ".zip")),
                ],
                check=True,
            )
        keys = {
            name: row["key"]
            for name, row in self.cli(self.consumer, "keys", arch="3510").items()
        }
        self.assertEqual(set(keys), set(planned))
        self.assertCountEqual(
            json.loads(self.lock.read_bytes())["bundle_keys"], keys.values()
        )
        self.assertEqual(
            {x.stem for x in (transfer / "bundles").glob("*.zip")}, set(keys.values())
        )
        for broken in (False, True):
            checkout = self.checkout("mixed") if broken else self.consumer
            area = self.base / ("partial-job" if broken else "clean-job")
            dest = area / ".third-party-ci"
            shutil.copytree(transfer / "bundles", dest / "bundles")
            shutil.copy2(self.lock, dest / "artifacts.json")
            if broken:
                (dest / "bundles" / (keys[REGULAR] + ".zip")).write_bytes(b"corrupt")
                (dest / "bundles" / (keys[EXPERIMENTAL] + ".zip")).unlink()
                # A stale store from an interrupted job must not supply either missing unit.
                shutil.copytree(transfer / "objects", dest / "objects", symlinks=True)
            workflow(checkout, area, "restore", APPROVED_LOCK=self.lock_id())
            expected = {n: not broken or n not in (REGULAR, EXPERIMENTAL) for n in keys}
            self.assertEqual(self.native(checkout, "read", arch="3510"), expected)
            if not broken:
                [vendor] = list((checkout / "build").rglob(vendor_name))
                lib = vendor / relative_mode_path
                self.assertEqual(stat.S_IMODE(lib.stat().st_mode), 0o444)
                self.assertEqual(stat.S_IMODE(lib.parent.stat().st_mode), 0o550)
                self.assertEqual(os.readlink(lib.with_name("alias.so")), lib.name)

    def test_external_payload_symlink_is_rejected_before_local_publication(self):
        self.seed_and_lock(REGULAR)
        obj = self.cli(self.producer, "export", "--unit", REGULAR)[REGULAR]
        payload = self.store / obj["key"] / "payload"
        (license_path,) = payload.rglob("LICENSE")
        outside = self.base / "outside-license"
        outside.write_bytes(license_path.read_bytes())
        license_path.unlink()
        license_path.symlink_to(outside)
        result = self.cli(self.consumer, "restore", "--unit", REGULAR)
        self.assertEqual(result[REGULAR]["status"], "miss")
        self.assertFalse(self.native(self.consumer, "read", REGULAR)[REGULAR])
        self.assertEqual(outside.read_text(), "fixture license")

    def test_untrusted_lock_is_rejected_before_restore(self):
        self.seed_and_lock(REGULAR)
        self.cli(
            self.consumer,
            "restore",
            "--unit",
            REGULAR,
            lock_id=OTHER,
            expected_error="artifact lock SHA-256 mismatch",
        )
        self.assertFalse((self.consumer / "build/third_party").exists())

    def test_two_exporters_publish_one_reusable_object(self):
        self.seed_and_lock(REGULAR)
        with ThreadPoolExecutor(max_workers=2) as threads:
            jobs = [
                threads.submit(self.cli, self.producer, "export", "--unit", REGULAR)
                for _ in range(2)
            ]
            statuses = [job.result()[REGULAR]["status"] for job in jobs]
        self.assertCountEqual(statuses, ["exported", "existing"])
        result = self.cli(self.consumer, "restore", "--unit", REGULAR)
        self.assertEqual(result[REGULAR]["status"], "restored")
        self.assertTrue(self.native(self.consumer, "read", REGULAR)[REGULAR])
        other_env = self.cli(self.consumer, "restore", "--unit", REGULAR, env_id=OTHER)
        self.assertEqual(other_env[REGULAR]["status"], "miss")
        self.assertFalse(self.native(self.consumer, "read", REGULAR)[REGULAR])


class BundleRejectionTests(unittest.TestCase):
    def test_malformed_bundles_cannot_publish_or_follow_a_link(self):
        path = PROJECT / ".github/scripts/third_party_cache_bundle.py"
        spec = importlib.util.spec_from_file_location("ci_bundle", path)
        bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bundle)
        rows = [
            [".", "dir", 0o700],
            ["producer.json", "file", 0o600, 2, hashlib.sha256(b"{}").hexdigest()],
            ["payload", "dir", 0o550],
        ]
        cases = [
            [rows[1]],
            [["/outside", "dir", 0o700]],
            [["payload/../outside", "dir", 0o700]],
            [["payload/external", "link", 0o777, "../../outside"]],
            [
                ["payload/link", "link", 0o777, "."],
                ["payload/link/child", "dir", 0o700],
            ],
            [["payload/special", "fifo", 0o600]],
            [["payload/suid", "dir", 0o4755]],
            [["payload/bad", "file", 0o600, 2, "f" * 64]],
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root / "outside"
            outside.write_text("untouched")
            for index, extra in enumerate(cases):
                with self.subTest(rows=extra):
                    envelope = root / f"{index}.zip"
                    with zipfile.ZipFile(envelope, "w") as z:
                        z.writestr("manifest.json", json.dumps([1, rows + extra]))
                        z.writestr("data/1", b"{}")
                        if index == len(cases) - 1:
                            z.writestr("data/3", b"{}")
                    with self.assertRaises((ValueError, OSError)):
                        bundle.unpack(envelope, root / "target")
                    self.assertFalse((root / "target").exists())
                    self.assertEqual(outside.read_text(), "untouched")


class CacheWorkflowTests(unittest.TestCase):
    def setUp(self):
        path = PROJECT / ".github/scripts/third_party_cache_workflow.py"
        spec = importlib.util.spec_from_file_location("ci_workflow", path)
        self.workflow = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.workflow)

    def test_environment_id_tracks_toolchain_and_torch_without_package_inventory(self):
        torch = mock.Mock(__version__="2.13.0")
        torch.compiled_with_cxx11_abi.return_value = False
        versions = {"torch-npu": "2.13.0", "pytest": "8.0.0"}

        def identity():
            with contextlib.redirect_stdout(io.StringIO()) as log:
                self.workflow.identity()
            line = log.getvalue().splitlines()[-1]
            return json.loads(line[line.index("{") :])

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(sys.modules, torch=torch),
            mock.patch.dict(os.environ, CC="cc", CXX="c++"),
            mock.patch.object(self.workflow, "version", versions.__getitem__),
            mock.patch.object(subprocess, "check_output") as probe,
        ):
            runtime = Path(tmp) / "libstdc++.so.6"
            write(runtime, "v1")
            tools = {
                ("cc", "--version"): "gcc 12",
                ("c++", "--version"): "g++ 12",
                ("c++", "-print-file-name=libstdc++.so.6"): str(runtime),
            }
            # Any unrelated package inventory command (e.g. dpkg-query) fails.
            probe.side_effect = lambda args, **kwargs: tools[tuple(args)]
            original = identity()
            versions["pytest"] = "8.0.1"
            self.assertEqual(identity(), original)
            with mock.patch.object(torch, "__version__", "2.15.0"):
                self.assertNotEqual(identity(), original)
            with mock.patch.dict(versions, {"torch-npu": "2.15.0"}):
                self.assertNotEqual(identity(), original)
            with mock.patch.object(torch.compiled_with_cxx11_abi, "return_value", True):
                self.assertNotEqual(identity(), original)
            with mock.patch.dict(tools, {("c++", "--version"): "g++ 13"}):
                self.assertNotEqual(identity(), original)
            write(runtime, "v2")
            self.assertNotEqual(identity(), original)

    def test_transfer_steps_follow_unit_count_and_reject_invalid_keys(self):
        keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(5)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(self.workflow, "output") as output,
        ):
            self.workflow.TRANSFER = Path(tmp)
            for publish, mode in ((True, "publish"), (False, "restore")):
                action = Path(tmp) / f"{mode}-bundles/action.yml"
                self.workflow.bundle_action([], publish=publish)
                for invalid in (keys + keys[:1], ["bad-key"]):
                    with self.assertRaises(ValueError):
                        self.workflow.bundle_action(invalid, publish=publish)
                self.assertFalse(action.exists())
                output.assert_not_called()

                self.workflow.bundle_action(keys, publish=publish)
                steps = json.loads(action.read_text())["runs"]["steps"]
                self.assertEqual(
                    [step["with"]["key"] for step in steps],
                    [f"sgl-ci-tp-bundle-v3-{key}" for key in keys],
                )
                for step, key in zip(steps, keys):
                    self.assertEqual(
                        step["with"]["path"], f".third-party-ci/bundles/{key}.zip"
                    )
                    if publish:
                        self.assertEqual(
                            step["uses"], "./.github/actions/publish-cache-entry"
                        )
                    else:
                        self.assertTrue(
                            step["uses"].startswith("actions/cache/restore@")
                        )
                output.assert_called_once_with("transfer", "true")
                output.reset_mock()

    def test_has_complete_bundles_requires_all_regular_bundle_files(self):
        keys = ["a" * 64, "b" * 64]
        with tempfile.TemporaryDirectory() as tmp:
            transfer = Path(tmp)
            self.workflow.TRANSFER = transfer
            write(
                transfer / "artifacts.json",
                json.dumps({"bundle_keys": keys}),
            )
            self.assertFalse(self.workflow.has_complete_bundles(transfer))

            for key in keys:
                write(transfer / "bundles" / f"{key}.zip", key)
            self.assertTrue(self.workflow.has_complete_bundles(transfer))

            (transfer / "bundles" / f"{keys[0]}.zip").unlink()
            (transfer / "bundles" / f"{keys[0]}.zip").symlink_to(
                transfer / "bundles" / f"{keys[1]}.zip"
            )
            self.assertFalse(self.workflow.has_complete_bundles(transfer))

    def test_check_bundles_rejects_missing_and_symlink_files(self):
        keys = ["c" * 64]
        with tempfile.TemporaryDirectory() as tmp:
            transfer = Path(tmp)
            lock = transfer / "artifacts.json"
            write(lock, json.dumps({"bundle_keys": keys}))
            self.workflow.TRANSFER = transfer
            self.workflow.LOCK = lock
            bundle_path = lambda key: transfer / "bundles" / f"{key}.zip"
            with (
                mock.patch.object(
                    self.workflow, "bundle_path", side_effect=bundle_path
                ),
                mock.patch.object(self.workflow, "output") as output,
            ):
                with self.assertRaisesRegex(ValueError, "missing bundle files"):
                    self.workflow.check_bundles()

                write(bundle_path(keys[0]), "bundle")
                self.workflow.check_bundles()
                output.assert_called_once_with("lock", self.workflow.hash_file(lock))

                Path(bundle_path(keys[0])).unlink()
                Path(bundle_path(keys[0])).symlink_to(lock)
                with self.assertRaisesRegex(ValueError, "missing bundle files"):
                    self.workflow.check_bundles()

    def test_verification_requires_exact_setup_hits(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, APPROVED_LOCK=ENV_ID),
            mock.patch.object(
                self.workflow,
                "cli",
                return_value=[
                    {"name": n, "status": "key"} for n in ("first", "second")
                ],
            ),
        ):
            path = Path(tmp) / "build.log"
            hits = "Third-party cache hit: second\nThird-party cache hit: first\n"
            write(path, hits)
            self.workflow.check_hits(path)
            for bad in ("", hits + hits, hits.replace("hit", "miss", 1)):
                write(path, bad)
                with self.assertRaisesRegex(ValueError, "Expected full"):
                    self.workflow.check_hits(path)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native-fixture"]:
        native_cache(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
    else:
        unittest.main()
