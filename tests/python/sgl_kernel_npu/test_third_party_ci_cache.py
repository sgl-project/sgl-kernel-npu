"""Exercise the opt-in cache CLI without a CANN compiler, device or external store."""

import hashlib
import importlib.util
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

PROJECT = Path(__file__).resolve().parents[3]
TEST_FILE = Path(__file__).resolve()
SCRIPT = Path("scripts/third_party_ci_cache.py")
REGULAR = "sgl_ops_transformer"
EXPERIMENTAL = "sgl_ops_transformer_experimental"
IMAGE = "sha256:" + "1" * 64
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
        image=IMAGE,
        lock_id=None,
        expected_error=None,
    ):
        options = [
            "--arch-version",
            arch,
            "--jobs",
            str(jobs),
            "--environment-id",
            image,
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
        self.native(self.producer, "seed", *names, arch=arch, jobs=jobs)
        self.lock = self.base / f"lock-{len(list(self.base.glob('lock-*')))}.json"
        select = [s for name in names for s in ("--unit", name)]
        summary = self.run_python(
            self.producer,
            str(SCRIPT),
            "lock",
            "--arch-version",
            arch,
            "--jobs",
            str(jobs),
            "--environment-id",
            IMAGE,
            "--artifact-lock",
            str(self.lock),
            *select,
        )
        self.assertEqual(summary["dependency_lock_id"], self.lock_id())

    def test_keys_follow_inputs_across_four_configurations_and_two_workspaces(self):
        all_keys = set()
        for sdk, arch in product(("9.1.0", "9.2.0"), ("2201", "3510")):
            write(self.sdk / "version.cfg", f"version={sdk}\n")
            with self.subTest(sdk=sdk, arch=arch):
                self.seed_and_lock(arch=arch)
                left = self.cli(self.producer, "keys", arch=arch)
                right = self.cli(self.consumer, "keys", arch=arch)
                self.assertEqual(set(left), set(right))
                count = 4 if (sdk, arch) == ("9.2.0", "3510") else 3
                self.assertEqual(len(left), count)
                for name, unit in left.items():
                    self.assertEqual(unit["key"], right[name]["key"])
                    self.assertNotEqual(
                        unit["local_fingerprint"], right[name]["local_fingerprint"]
                    )
                    self.assertNotIn(unit["key"], all_keys)
                    all_keys.add(unit["key"])
        for change in ({"jobs": 32}, {"image": OTHER}):
            with self.subTest(change=change):
                seen = self.cli(self.consumer, "keys", arch="3510", **change)[REGULAR]
                self.assertEqual(seen["status"], "miss")
                self.assertNotIn("key", seen)
        adapter = self.consumer / "third_party/ops_transformer/build.py"
        with adapter.open("a") as stream:
            stream.write("\n# changed adapter content\n")
        seen = self.cli(self.consumer, "keys", arch="3510")[REGULAR]
        self.assertEqual(seen["status"], "miss")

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
        self.native(self.producer, "seed", arch="3510")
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
                    BUILD_ENV_ID=IMAGE,
                    GITHUB_WORKSPACE=str(area),
                    GITHUB_OUTPUT=str(area / "outputs"),
                    **env,
                ),
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

        seed = self.base / "seed-job"
        transfer = seed / ".third-party-ci"
        (transfer / "bundles").mkdir(parents=True)
        workflow(self.producer, seed, "seed")
        self.lock = transfer / "artifacts.json"
        keys = {
            name: row["key"]
            for name, row in self.cli(self.consumer, "keys", arch="3510").items()
        }
        self.assertEqual(len(keys), 4)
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
        other_env = self.cli(self.consumer, "restore", "--unit", REGULAR, image=OTHER)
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


class PreparedImageTests(unittest.TestCase):
    def test_dependency_receipt_requires_matching_inputs_and_tools(self):
        path = PROJECT / ".github/scripts/third_party_cache_workflow.py"
        spec = importlib.util.spec_from_file_location("ci_workflow", path)
        workflow = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(workflow)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdk = root / "sdk"
            write(sdk / "version.cfg", "version=9.2.0\n")
            scripts = tuple(str(root / name) for name in workflow.INSTALL_SCRIPTS)
            for name in scripts:
                write(Path(name), "installer revision 1")
            workflow.PREPARED_RECEIPT = root / "image/receipt.json"
            workflow.INSTALL_SCRIPTS = scripts
            env = {
                "ASCEND_HOME_PATH": str(sdk),
                "CANN_VERSION": "9.2.0",
                "NPU_HARDWARE": "950",
                "EXPECTED_HOST": "x86_64",
            }
            packages = {
                "torch",
                "torch-npu",
                "triton-ascend",
                "setuptools",
                "wheel",
                "build",
                "pybind11",
            }
            inventory = {
                "python_packages": [(p, "1") for p in sorted(packages)],
                "dpkg": ["compiler-12"],
                "torch_cxx11_abi": False,
            }
            with (
                mock.patch.dict(os.environ, env),
                mock.patch.dict(
                    sys.modules, {"torch": mock.Mock(__version__="2.13.0")}
                ),
                mock.patch.object(
                    sys, "path", [str(PROJECT / "python/sgl_kernel_npu"), *sys.path]
                ),
                mock.patch.object(workflow.platform, "machine", return_value="x86_64"),
                mock.patch.object(
                    workflow, "installed_environment", return_value=inventory
                ),
                mock.patch.object(
                    workflow.subprocess, "check_output", return_value="tool v1"
                ) as tool,
            ):
                self.assertFalse(workflow.prepared())
                workflow.record_preparation()
                self.assertTrue(workflow.prepared())
                with mock.patch.object(sys.modules["torch"], "__version__", "2.13.1"):
                    self.assertFalse(workflow.prepared())
                write(sdk / "compiler/version.info", "build=B062")
                self.assertFalse(workflow.prepared())
                (sdk / "compiler/version.info").unlink()
                for name in scripts:
                    Path(name).write_text("installer revision 2")
                    self.assertFalse(workflow.prepared())
                    Path(name).write_text("installer revision 1")
                for field, value in (
                    ("CANN_VERSION", "9.1.0"),
                    ("EXPECTED_HOST", "aarch64"),
                    ("NPU_HARDWARE", "a3"),
                    ("TRITON_ASCEND_WHL", "custom.whl"),
                ):
                    with mock.patch.dict(os.environ, {field: value}):
                        self.assertFalse(workflow.prepared())
                inventory["dpkg"] = ["compiler-13"]
                self.assertFalse(workflow.prepared())
                inventory["dpkg"] = ["compiler-12"]
                inventory["torch_cxx11_abi"] = True
                self.assertFalse(workflow.prepared())
                inventory["torch_cxx11_abi"] = False
                tool.side_effect = FileNotFoundError("compiler unavailable")
                self.assertFalse(workflow.prepared())
                tool.side_effect = None
                self.assertTrue(workflow.prepared())
                with mock.patch.object(Path, "read_text", side_effect=PermissionError):
                    self.assertFalse(workflow.prepared())
                workflow.PREPARED_RECEIPT.write_text("{")
                self.assertFalse(workflow.prepared())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native-fixture"]:
        native_cache(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
    else:
        unittest.main()
