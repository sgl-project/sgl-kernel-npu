"""Test the isolated promotion check with real profiles and a tiny host library."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".github/scripts/third_party_wheel_smoke.py"
INIT = ROOT / "python/sgl_kernel_npu/sgl_kernel_npu/__init__.py"
OPAPI = "op_api/lib/libcust_opapi.so"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class WheelSmokeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.site = self.root / "site"
        self.package = self.site / "sgl_kernel_npu"
        self.lock = self.root / "artifacts.json"
        self.library = self.root / "probe.so"
        self.arch, self.cann = "3510", "9.2.0"

    def prepare(self, *, valid_library=False):
        data = b"invalid shared object"
        if valid_library:
            if not shutil.which("cc"):
                self.skipTest("The success case needs a host C compiler")
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", self.library],
                input=b"int probe(void) { return 0; }",
                check=True,
            )
            data = self.library.read_bytes()
        # Exercise the package's real startup, substituting only the host runtime.
        write(self.site / "torch_npu.py", b"")
        write(
            self.site / "torch.py",
            b"""
class ops:
    loaded_libraries = set()
    load_library = loaded_libraries.add
    class sgl_cann_recipes_infer:
        pass
""",
        )
        write(self.package / "__init__.py", INIT.read_bytes())
        write(self.package / "lib/libsgl_kernel_npu.so", data)
        write(self.package / "_cann/vendors/sgl_kernel_npu" / OPAPI, data)
        self.units, locked = [], []
        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
            import third_party_ci_cache as cache
            from build_tools.torch_wheel import wheel_build_tag

            self.build_tag = wheel_build_tag
            for item in cache.tp.resolve_plan(self.cann, self.arch, 32):
                _, details = cache.tp.build_fingerprint(item)
                inputs = cache.portable_inputs(details, item["builder"])
                entry = cache.selection(item, inputs, "fixture", {})
                locked.append(dict(entry, content_sha256="a" * 64))
                vendor = item["vendor_name"]
                write(self.package / "_cann/vendors" / vendor / OPAPI, data)
                recipes = item["builder"] == "cann_recipes_infer"
                folder = self.package / "_third_party" / item["name"]
                if recipes:
                    source = "import torch\n" + "".join(
                        f"{op} = torch.ops.{item['name']}.{op} = lambda: None\n"
                        for op in item["ops"]
                    )
                    write(folder / "__init__.py", source.encode())
                else:
                    write(folder / "__init__.py", b"from .ops import *\n")
                    op = item["ops"][0]
                    module = op if self.arch == "3510" else "group." + op
                    write(
                        folder / "ops/__init__.py",
                        f"from .{module} import *\n".encode(),
                    )
                    path = (
                        f"{op}.py" if self.arch == "3510" else f"group/{op}/__init__.py"
                    )
                    write(folder / "ops" / path, b"")
                self.units.append(
                    dict(
                        item,
                        vendor_directory=vendor,
                        files={OPAPI: hashlib.sha256(data).hexdigest()},
                        binding="precompiled" if recipes else "upstream_jit",
                        opapi_soname="fixture",
                    )
                )
        self.lock.write_text(json.dumps(dict(schema=1, units=locked)))
        self.digest = "sha256:" + hashlib.sha256(self.lock.read_bytes()).hexdigest()

    def pack(self):
        manifest = dict(
            arch_version=self.arch,
            operators=["fixture"],
            operators_by_type={"cann": ["fixture"]},
            selection_kind="all",
            third_party=self.units,
        )
        write(self.package / "_build_manifest.json", json.dumps(manifest).encode())
        self.wheel = (
            self.root / f"fixture-1-{self.build_tag(manifest)}-py3-none-linux.whl"
        )
        with zipfile.ZipFile(self.wheel, "w") as archive:
            archive.writestr("fixture.dist-info/WHEEL", b"Root-Is-Purelib: false\n")
            for path in self.package.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(self.site))

    def check(self, error=None):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                SCRIPT,
                "--site",
                self.site,
                "--wheel",
                self.wheel,
                "--artifact-lock",
                self.lock,
                "--dependency-lock-id",
                self.digest,
                "--arch-version",
                self.arch,
                "--cann-version",
                self.cann,
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"{len(self.units)} third-party units", result.stdout)

    def test_full_wheel_loads_host_libraries_and_bindings(self):
        self.prepare(valid_library=True)
        self.pack()
        self.check()
        write(self.package / "_third_party/sgl_cann_recipes_infer/__init__.py", b"")
        self.pack()
        self.check("Missing precompiled binding")

    def test_full_wheel_without_recipes(self):
        self.arch, self.cann = "2201", "9.3.0"
        self.prepare(valid_library=True)
        self.pack()
        self.check()
        write(self.package / "_third_party/sgl_ops_transformer/ops/__init__.py", b"")
        self.pack()
        self.check("Missing installed operator modules")
        write(self.package / "_third_party/sgl_ops_transformer/__init__.py", b"")
        self.pack()
        self.check("Missing installed operator modules")

    def test_rejects_bad_lock_missing_unit_or_wrong_commit(self):
        self.prepare()
        self.pack()
        self.lock.write_bytes(self.lock.read_bytes() + b"\n")
        self.check("artifact lock SHA-256 mismatch")
        self.digest = "sha256:" + hashlib.sha256(self.lock.read_bytes()).hexdigest()
        self.units[-1]["commit"] = "0" * 40
        self.pack()
        self.check("differs from candidate recipe")
        self.units.pop()
        self.pack()
        self.check("all candidate units")

    def test_rejects_unloadable_library_and_tampered_installation(self):
        self.prepare()
        self.pack()
        self.check("libcust_opapi.so")
        write(self.package / "lib/libsgl_kernel_npu.so", b"replaced")
        self.check("Wheel content differs")


if __name__ == "__main__":
    unittest.main()
