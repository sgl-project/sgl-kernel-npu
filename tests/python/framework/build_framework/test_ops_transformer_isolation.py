"""Exercise config-driven symbol isolation for bundled ops-transformer operators."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
BUILD_SPEC = importlib.util.spec_from_file_location(
    "ops_transformer_build", ROOT / "third_party/ops_transformer/build.py"
)
build = importlib.util.module_from_spec(BUILD_SPEC)
with patch.object(
    sys,
    "path",
    [str(ROOT / "python/sgl_kernel_npu"), str(ROOT), *sys.path],
):
    BUILD_SPEC.loader.exec_module(build)


class OpsTransformerIsolationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_mhc_pre_sinkhorn_isolation_rewrites_hpp_and_symbols(self):
        self.write(
            "mhc/mhc_pre_sinkhorn/op_host/op_api/mhc_pre_sinkhorn.cpp",
            "\n".join(
                (
                    "MhcPreSinkhorn",
                    "MhcPreSinkhornV2",
                    "MhcPreSinkhornBackward",
                    "mhc_pre_sinkhorn",
                    "mhc_pre_sinkhorn_v2",
                    "mhc_pre_sinkhorn_backward",
                    "MHC_PRE_SINKHORN",
                    "ACLNN_MHC_PRE_SINKHORN",
                    "aclnnMhcPreSinkhorn",
                    "aclnn_mhc_pre_sinkhorn",
                )
            ),
        )
        self.write(
            "mhc/mhc_pre_sinkhorn/op_host/op_api/mhc_pre_sinkhorn.hpp",
            "struct MhcPreSinkhorn {};\n",
        )
        self.write(
            "mhc/mhc_pre_sinkhorn/CMakeLists.txt",
            "set(OP mhc_pre_sinkhorn)\n",
        )
        self.write(
            "mhc/mhc_pre_sinkhorn/README.md",
            "MhcPreSinkhorn\n",
        )
        (self.root / "experimental/mhc").mkdir(parents=True)

        build._isolate_op(
            self.root,
            build._ISOLATE_OPS["mhc_pre_sinkhorn_v2"],
        )

        op = self.root / "experimental/mhc/mhc_pre_sinkhorn_v2"
        self.assertFalse((self.root / "mhc/mhc_pre_sinkhorn").exists())
        self.assertEqual(
            (op / "op_host/op_api/mhc_pre_sinkhorn_v2.cpp").read_text(),
            "\n".join(
                (
                    "MhcPreSinkhornV2",
                    "MhcPreSinkhornV2",
                    "MhcPreSinkhornBackward",
                    "mhc_pre_sinkhorn_v2",
                    "mhc_pre_sinkhorn_v2",
                    "mhc_pre_sinkhorn_backward",
                    "MHC_PRE_SINKHORN_V2",
                    "ACLNN_SGL_MHC_PRE_SINKHORN",
                    "aclnnSglMhcPreSinkhorn",
                    "aclnn_sgl_mhc_pre_sinkhorn",
                )
            ),
        )
        self.assertEqual(
            (op / "op_host/op_api/mhc_pre_sinkhorn_v2.hpp").read_text(),
            "struct MhcPreSinkhornV2 {};\n",
        )
        self.assertEqual(
            (op / "CMakeLists.txt").read_text(),
            "set(OP mhc_pre_sinkhorn_v2)\n",
        )
        self.assertEqual(
            (op / "README.md").read_text(),
            "MhcPreSinkhorn\n",
        )

    def test_megamoe_isolation_renames_symbols_and_patches_dump_mapping(self):
        self.write(
            "mc2/mega_moe/op_kernel/mega_moe.hpp",
            "\n".join(
                (
                    "MegaMoe",
                    "mega_moe",
                    "SglMegaMoe",
                    "sgl_mega_moe",
                    "aclnnMegaMoe",
                    "aclnn_mega_moe",
                )
            ),
        )
        self.write(
            "mc2/mega_moe/CMakeLists.txt",
            "set(OP mega_moe)\n",
        )
        dump = self.write(
            "mc2/common/utils/mc2_exception_dump.h",
            'const char* kOps[] = {{"MegaMoe", "Mc2MoeContext"}};\n',
        )

        build._isolate_op(self.root, build._ISOLATE_OPS["sgl_mega_moe"])

        op = self.root / "mc2/sgl_mega_moe"
        self.assertFalse((self.root / "mc2/mega_moe").exists())
        self.assertEqual(
            (op / "op_kernel/sgl_mega_moe.hpp").read_text(),
            "\n".join(
                (
                    "SglMegaMoe",
                    "sgl_mega_moe",
                    "SglMegaMoe",
                    "sgl_mega_moe",
                    "aclnnSglMegaMoe",
                    "aclnn_sgl_mega_moe",
                )
            ),
        )
        self.assertEqual(
            (op / "CMakeLists.txt").read_text(),
            "set(OP sgl_mega_moe)\n",
        )
        expected_dump = (
            'const char* kOps[] = {{"MegaMoe", "Mc2MoeContext"}, '
            '{"SglMegaMoe", "Mc2MoeContext"}};\n'
        )
        self.assertEqual(dump.read_text(), expected_dump)

        # Re-running the guarded patch on an already patched shared header
        # must leave it unchanged.
        second = self.root / "second"
        second.mkdir()
        second_dump = self.write(
            "second/mc2/common/utils/mc2_exception_dump.h",
            expected_dump,
        )
        (second / "mc2/mega_moe").mkdir(parents=True)
        build._isolate_op(second, build._ISOLATE_OPS["sgl_mega_moe"])
        self.assertEqual(second_dump.read_text(), expected_dump)

    def test_build_isolates_only_requested_operators(self):
        cases = (
            (
                "mhc_pre_sinkhorn_v2",
                "mhc/mhc_pre_sinkhorn",
                "experimental/mhc/mhc_pre_sinkhorn_v2",
                "mc2/mega_moe",
            ),
            (
                "sgl_mega_moe",
                "mc2/mega_moe",
                "mc2/sgl_mega_moe",
                "mhc/mhc_pre_sinkhorn",
            ),
        )
        for op, source_dir, isolated_dir, untouched_dir in cases:
            with self.subTest(op=op), tempfile.TemporaryDirectory() as temporary:
                source = Path(temporary) / "source"
                directory = Path(temporary) / "build"
                directory.mkdir()
                self.write_in(source, source_dir + "/CMakeLists.txt", "mega_moe\n")
                self.write_in(source, untouched_dir + "/CMakeLists.txt", "mhc\n")
                self.write_in(source, "build_out/pkg.run", "run\n")
                self.write_in(source, "LICENSE", "license\n")
                self.write_in(
                    source,
                    "mc2/common/utils/mc2_exception_dump.h",
                    '{"MegaMoe", "Mc2MoeContext"}\n',
                )
                (source / "experimental/mhc").mkdir(parents=True, exist_ok=True)
                item = {
                    "ops": [op],
                    "commands": [],
                    "python_bindings": False,
                    "license": "LICENSE",
                }

                def install(command, log_path, *, cwd=None, env=None):
                    if command[0] == "bash":
                        vendor = directory / "installed/vendors/vendor_test"
                        vendor.mkdir(parents=True)

                with patch.object(build, "run", install), patch.object(
                    build, "inspect_vendor"
                ):
                    result = build.build(item, source, directory)

                self.assertEqual(
                    result["vendor"], directory / "installed/vendors/vendor_test"
                )
                self.assertTrue((source / isolated_dir).is_dir())
                self.assertTrue((source / untouched_dir).is_dir())
                self.assertFalse((source / source_dir).exists())

    @staticmethod
    def write_in(root, relative, content):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path


if __name__ == "__main__":
    unittest.main()
