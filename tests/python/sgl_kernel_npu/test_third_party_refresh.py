"""Exercise the trusted incremental refresh with the real CLI and local reader."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import test_third_party_ci_cache as fixture

HELPER = fixture.PROJECT / ".github/scripts/third_party_cache_workflow.py"
PROFILE = "third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json"
DSV4 = "sgl_ops_transformer_dsv4"
TRANSFER = Path(".third-party-ci")

# Only replace the upstream compiler in disposable checkouts. A local hit,
# download, key match, export and validation still use the production readers.
COMPILER = """
platform.system = lambda: "Linux"
def _build_dependency(item, root):
    from test_third_party_ci_cache import make_artifacts
    with Path("built").open("a") as out:
        print(item["name"], file=out)
    if Path("fail").exists():
        raise RuntimeError("simulated upstream failure")
    fp, _ = build_fingerprint(item)
    return dict(config=item, **make_artifacts(root, item, fp))
"""


@unittest.skipUnless(os.name == "posix", "transfer needs POSIX locks and links")
class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.fs = fs = fixture.ThirdPartyCICacheTest()
        fs.setUp()
        self.addCleanup(fs.doCleanups)
        (fs.sdk / "version.cfg").write_text("version=9.2.0\n")
        self.origin, self.work = fs.producer, fs.consumer
        self.env = dict(
            fs.environment,
            CACHE_PROFILE="pr",
            ARCH_VERSION="3510",
            CANN_VERSION="9.2.0",
            BUILD_JOBS="16",
            BUILD_ENV_ID=fixture.IMAGE,
            PYTHONDONTWRITEBYTECODE="1",
        )

    def prepare(self, checkout):
        module = checkout / "python/sgl_kernel_npu/build_tools/third_party.py"
        with module.open("a") as stream:
            stream.write(
                "\nsys.path.insert(0, " + repr(str(fixture.TEST_FILE.parent)) + ")\n"
            )
            stream.write(COMPILER)
        dest = checkout / ".github/scripts/release_kernel.sh"
        dest.parent.mkdir(parents=True)
        shutil.copy2(HELPER.with_name("release_kernel.sh"), dest)

    def helper(self, command, *, checkout=None, error=None, **extra):
        cwd = checkout or self.work
        outputs = cwd / "outputs"
        outputs.write_text("")
        result = subprocess.run(
            [sys.executable, "-B", str(HELPER), command],
            cwd=cwd,
            env=dict(
                self.env, GITHUB_WORKSPACE=str(cwd), GITHUB_OUTPUT=str(outputs), **extra
            ),
            text=True,
            capture_output=True,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse(outputs.read_text())
        else:
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return dict(line.split("=", 1) for line in outputs.read_text().splitlines())

    def seed(self, release=False):
        for cwd in (self.origin, self.work):
            self.prepare(cwd)
        cmd = [sys.executable, "-B"]
        if release:
            # Keep release_kernel.sh, replacing just the runner login profile.
            tools = self.fs.base / "bin"
            tools.mkdir()
            scripts = {
                "bash": (
                    'if [[ "$1" == --login ]]; then\n'
                    f"  export ASCEND_HOME_PATH={shlex.quote(str(self.fs.sdk))}\n"
                    "  export CXXFLAGS=-DLOGIN_ONLY\n"
                    '  shift\nfi\nexec /bin/bash --noprofile "$@"'
                ),
                "python3": f'exec {shlex.quote(sys.executable)} -B "$@"',
            }
            for name, script in scripts.items():
                path = tools / name
                path.write_text("#!/bin/bash\n" + script + "\n")
                path.chmod(0o755)
            self.env.update(
                CACHE_PROFILE="release",
                BUILD_JOBS="32",
                PATH=str(tools) + os.pathsep + os.environ["PATH"],
            )
            cmd = ["bash", ".github/scripts/release_kernel.sh", "python3"]
        subprocess.run(
            [
                *cmd,
                str(fixture.TEST_FILE),
                "--native-fixture",
                "seed",
                "build/third_party",
                "3510",
                self.env["BUILD_JOBS"],
            ],
            env=self.env,
            cwd=self.origin,
            stdout=subprocess.PIPE,
            check=True,
        )
        src, dst = self.origin / TRANSFER, self.work / TRANSFER
        (src / "bundles").mkdir(parents=True)
        seed = self.helper("seed", checkout=self.origin)
        self.env["APPROVED_LOCK"] = seed["lock"]
        shutil.copytree(src / "bundles", dst / "bundles")
        shutil.copy2(src / "artifacts.json", dst / "artifacts.json")
        return seed

    def change_commit(self):
        path = self.work / PROFILE
        profile = json.loads(path.read_text())
        profile["commit"] = "c" * 40
        path.write_text(json.dumps(profile))

    def test_release_reuses_three_builds_one_then_freshly_verifies_all(self):
        old = self.seed(release=True)
        self.change_commit()
        self.helper("restore")
        self.helper("verify-restored", error="No verified restored entry")
        result = self.helper("refresh")
        self.assertEqual(set(result), {"key1", "lock"})
        self.assertNotIn(result["key1"], old.values())
        self.assertEqual((self.work / "built").read_text().splitlines(), [DSV4])
        candidate = self.work / TRANSFER
        self.assertEqual(
            [f.stem for f in (candidate / "bundles").iterdir()], [result["key1"]]
        )
        lock = (candidate / "artifacts.json").read_bytes()
        self.assertEqual(result["lock"], "sha256:" + hashlib.sha256(lock).hexdigest())
        self.assertEqual(len(json.loads(lock)["units"]), 4)

        # Independent consumer receives the new lock, three old ZIPs and one new ZIP.
        clean = self.fs.checkout("verification")
        self.prepare(clean)
        dst = clean / TRANSFER
        shutil.copytree(candidate / "bundles", dst / "bundles")
        (dst / "artifacts.json").write_bytes(lock)
        shutil.copy2(self.work / PROFILE, clean / PROFILE)
        for key in ("key1", "key2", "key3"):
            shutil.copy2(
                self.origin / TRANSFER / "bundles" / (old[key] + ".zip"),
                dst / "bundles",
            )
        self.env["APPROVED_LOCK"] = result["lock"]
        self.helper("restore", checkout=clean)
        self.helper("verify-restored", checkout=clean)
        self.assertEqual(self.helper("refresh", checkout=clean), {})
        self.assertFalse((clean / "built").exists())

    def test_repair_missing_and_bad_archives_even_when_keys_match(self):
        old = self.seed()
        bundles = self.work / TRANSFER / "bundles"
        (bundles / (old["key2"] + ".zip")).unlink()
        (bundles / (old["key3"] + ".zip")).write_bytes(b"broken")
        self.helper("restore")
        result = self.helper("refresh")
        self.assertEqual(set(result), {"key1", "key2", "lock"})
        self.assertEqual(
            (self.work / "built").read_text().splitlines(),
            [fixture.REGULAR, fixture.EXPERIMENTAL],
        )
        self.assertEqual(
            {f.stem for f in bundles.iterdir()}, {result["key1"], result["key2"]}
        )

    def test_deleted_unit_updates_only_the_lock(self):
        old = self.seed()
        (self.work / PROFILE).unlink()
        self.helper("restore")
        result = self.helper("refresh")
        self.assertEqual(set(result), {"lock"})
        self.assertNotEqual(result["lock"], old["lock"])
        self.assertFalse((self.work / "built").exists())

    def test_added_unit_is_compiled_and_included_in_the_full_lock(self):
        (self.origin / PROFILE).unlink()
        old = self.seed()
        self.assertNotIn("key4", old)
        self.helper("restore")
        result = self.helper("refresh")
        self.assertEqual(set(result), {"key1", "lock"})
        self.assertEqual((self.work / "built").read_text().splitlines(), [DSV4])
        lock = json.loads((self.work / TRANSFER / "artifacts.json").read_bytes())
        self.assertEqual(len(lock["units"]), 4)

    def test_common_builder_change_can_rebuild_all_units(self):
        old = self.seed()
        with (self.work / "python/sgl_kernel_npu/build_tools/third_party.py").open(
            "a"
        ) as stream:
            stream.write("\n# changed common build code\n")
        self.helper("restore")
        result = self.helper("refresh")
        self.assertEqual(set(result), {"key1", "key2", "key3", "key4", "lock"})
        self.assertTrue(set(result.values()).isdisjoint(old.values()))
        self.assertEqual(len((self.work / "built").read_text().splitlines()), 4)

    def test_drift_and_missing_lock_are_not_bootstrap_requests(self):
        self.seed()
        self.change_commit()
        self.helper(
            "refresh", BUILD_ENV_ID=fixture.OTHER, error="Build environment changed"
        )
        self.helper("refresh", CXXFLAGS="-DCHANGED", error="Build environment changed")
        self.helper(
            "refresh", APPROVED_LOCK=fixture.OTHER, error="invalid approved lock"
        )
        path = self.work / TRANSFER / "artifacts.json"
        legacy = json.loads(path.read_bytes())
        del legacy["build_environment_sha256"]
        path.write_text(json.dumps(legacy))
        legacy_id = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        self.helper(
            "refresh", APPROVED_LOCK=legacy_id, error="Missing build environment"
        )
        path.unlink()
        self.helper("refresh", error="invalid approved lock")
        self.assertFalse((self.work / "built").exists())

    def test_untracked_local_record_cannot_pass_as_a_download(self):
        self.seed()
        self.helper("restore")
        path = next((self.work / "build/third_party/cache").glob("*.json"))
        record = json.loads(path.read_text())
        del record["ci_cache"]
        path.write_text(json.dumps(record))
        for command in ("refresh", "verify-restored"):
            self.helper(command, error="local-preserved")
        self.assertFalse((self.work / "built").exists())

    def test_compile_failure_publishes_nothing(self):
        self.seed()
        self.change_commit()
        self.helper("restore")
        (self.work / "fail").touch()
        self.helper("refresh", error="simulated upstream failure")
        self.assertEqual(
            (self.origin / TRANSFER / "artifacts.json").read_bytes(),
            (self.work / TRANSFER / "artifacts.json").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
