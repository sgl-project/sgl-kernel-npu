"""Exercise the root setup.py and inspect real wheels without an Ascend SDK."""

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[4]


class WheelContentsTest(unittest.TestCase):
    def test_operator_wheel(self):
        cases = [
            ("2201", ["ascend910b", "ascend910_93"]),
            ("3510", ["ascend950"]),
        ]
        for arch, compute_units in cases:
            with self.subTest(arch=arch), contextlib.ExitStack() as stack:
                tmp_path = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                stack.enter_context(
                    patch.object(
                        sys,
                        "path",
                        [str(PROJECT_ROOT / "python/sgl_kernel_npu"), *sys.path],
                    )
                )
                from build_tools import cann, torch_wheel

                spec = importlib.util.spec_from_file_location(
                    "build_setup", PROJECT_ROOT / "setup.py"
                )
                setup = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(setup)
                # Keep setup.py's output cleanup away from the developer's wheels.
                setup.PROJECT_ROOT = tmp_path

                # Stand in for native compilation and bdist_wheel version imports.
                vendor = tmp_path / "vendor"
                vendor.mkdir()
                (vendor / "version.info").write_text(arch)
                native = cann.CannBuild(
                    directory=tmp_path / "cann",
                    cann_operators=("apply_token_bitmask",),
                    vendor=vendor,
                    arch_version=arch,
                    selection_kind="custom",
                )
                lib = tmp_path / "torch/lib/libsgl_kernel_npu.so"
                lib.parent.mkdir(parents=True)
                lib.write_bytes(b"stub")
                for module in ("torch", "torch_npu"):
                    (tmp_path / f"{module}.py").write_text('__version__ = "2.13.0"\n')
                stack.enter_context(
                    patch.dict(os.environ, {"PYTHONPATH": str(tmp_path)})
                )

                def skip_cmake(command, *args, **kwargs):
                    if command[0] != "cmake":
                        return cann.run(command, *args, **kwargs)

                stack.enter_context(patch.object(torch_wheel, "run", skip_cmake))
                build_cann = stack.enter_context(
                    patch.object(setup, "build_cann", return_value=native)
                )
                setup.main(
                    [
                        "--arch-version",
                        arch,
                        "--ops",
                        "apply_token_bitmask",
                        "--without-third-party",
                    ]
                )
                self.assertEqual(
                    build_cann.call_args.args, (arch, native.cann_operators)
                )

                (wheel,) = (tmp_path / "output").glob("*.whl")
                self.assertIn(f"-1_refactor_{arch}_custom_", wheel.name)
                with ZipFile(wheel) as archive:
                    names = archive.namelist()
                    self.assertIn(
                        "sgl_kernel_npu/operators/norm/gemma_rmsnorm.py", names
                    )
                    self.assertIn(
                        "sgl_kernel_npu/implementation/torch_native/norm/gemma_rmsnorm.py",
                        names,
                    )
                    self.assertIn("sgl_kernel_npu/lib/libsgl_kernel_npu.so", names)
                    self.assertNotIn("sgl_kernel_npu/norm/gemma_rmsnorm.py", names)
                    self.assertFalse(any("target_providers/" in name for name in names))
                    self.assertEqual(
                        archive.read(
                            "sgl_kernel_npu/_cann/vendors/sgl_kernel_npu/version.info"
                        ).decode(),
                        arch,
                    )
                    manifest = json.loads(
                        archive.read("sgl_kernel_npu/_build_manifest.json")
                    )
                    self.assertEqual(manifest["arch_version"], arch)
                    self.assertEqual(manifest["compute_units"], compute_units)
                    self.assertEqual(manifest["operators"], ["apply_token_bitmask"])


if __name__ == "__main__":
    unittest.main()
