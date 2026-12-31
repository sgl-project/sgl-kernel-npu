"""Exercise third-party Python dependency profiles and import-time checks on CPU."""

import importlib.metadata
import importlib.util
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[4]
PACKAGE_ROOT = PROJECT_ROOT / "python" / "sgl_kernel_npu"
# Import the checkout's build_tools through a temporary sys.path entry. Leaving
# python/sgl_kernel_npu on sys.path shadows the installed sgl_kernel_npu package,
# so the session-scoped npu_runtime fixture in tests/python/framework/conftest.py
# imports the checkout package and fails to load
# python/sgl_kernel_npu/sgl_kernel_npu/lib/libsgl_kernel_npu.so, which the kernel
# test jobs never build (OSError: Could not load this library).
with patch.object(sys, "path", [str(PACKAGE_ROOT), *sys.path]):
    from build_tools.third_party import resolve_plan, resolve_python_dependencies

_DEP_CHECK_PATH = PACKAGE_ROOT / "sgl_kernel_npu" / "_dep_check.py"
_dep_check_spec = importlib.util.spec_from_file_location(
    "_sgl_test_dep_check", _DEP_CHECK_PATH
)
dep_check = importlib.util.module_from_spec(_dep_check_spec)
_dep_check_spec.loader.exec_module(dep_check)


def _sample_manifest(*, warn_if_missing=True):
    deps = resolve_python_dependencies("9.2.0", "3510", source_root=PROJECT_ROOT)
    deps["cannbot-dsl"]["warn_if_missing"] = warn_if_missing
    return {
        "schema_version": 1,
        "cann_version": "9.2.0",
        "arch_version": "3510",
        "python_dependencies": deps,
    }


class PythonDependencyProfileTest(unittest.TestCase):
    def test_flash_kda_is_python_only_on_arch35(self):
        for version in ("9.2.0", "9.3.0"):
            for arch in ("2201", "3510"):
                plan = resolve_plan(version, arch, third_party=["ops_transformer"])
                for item in plan:
                    with self.subTest(version=version, arch=arch, name=item["name"]):
                        expected = (
                            arch == "3510" and item["name"] == "sgl_ops_transformer"
                        )
                        self.assertNotIn("flash_kda", item["ops"])
                        self.assertEqual("flash_kda" in item["python_ops"], expected)
                        for cmd in item["commands"]:
                            self.assertEqual(
                                "flash_kda" in " ".join(cmd),
                                expected and "--torch_extension" in cmd,
                            )

    def test_resolve_plan_ignores_python_deps_profile(self):
        for version in ("9.1.0", "9.2.0", "9.3.0"):
            for arch in ("2201", "3510"):
                with self.subTest(version=version, arch=arch):
                    plan = resolve_plan(version, arch, source_root=PROJECT_ROOT)
                    self.assertTrue(all(item["name"] != "python_deps" for item in plan))

    def test_resolve_plan_rejects_python_deps_as_third_party_selector(self):
        with self.assertRaisesRegex(ValueError, "Third-party profiles not found"):
            resolve_plan(
                "9.2.0",
                "3510",
                source_root=PROJECT_ROOT,
                third_party=("python_deps",),
            )

    def test_resolve_python_deps_arch35_includes_cannbot_dsl(self):
        cases = (
            ("9.2.0", "==0.8.5"),
            ("9.3.0", "==0.8.5"),
            ("9.3.0-beta.2", "==0.8.5"),
        )
        for version, expected_spec in cases:
            with self.subTest(version=version):
                deps = resolve_python_dependencies(
                    version, "3510", source_root=PROJECT_ROOT
                )
                self.assertEqual(list(deps), ["cannbot-dsl"])
                rule = deps["cannbot-dsl"]
                self.assertEqual(rule["spec"], expected_spec)
                self.assertEqual(rule["import_name"], "cannbotdsl")
                self.assertIs(rule["check_on_import"], True)
                self.assertIs(rule["warn_if_missing"], True)
                self.assertIn("cannbot-dsl" + expected_spec, rule["description"])

    def test_resolve_python_deps_empty_when_not_applicable(self):
        cases = (
            ("9.1.0", "2201"),
            ("9.1.0", "3510"),
            ("9.2.0", "2201"),
            ("9.3.0", "2201"),
            ("9.9.9", "3510"),
        )
        for version, arch in cases:
            with self.subTest(version=version, arch=arch):
                deps = resolve_python_dependencies(
                    version, arch, source_root=PROJECT_ROOT
                )
                self.assertEqual(deps, {})

    def test_resolve_python_deps_validates_schema(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            profile_dir = tmp_path / "third_party" / "profiles" / "cann-9.2.0"
            profile_dir.mkdir(parents=True)
            config_path = profile_dir / "python_deps.json"

            config_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dependencies": {
                            "cannbot-dsl": {"spec": "not-a-spec"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "Invalid Python dependency version specifier"
            ):
                resolve_python_dependencies("9.2.0", "3510", source_root=tmp_path)

            config_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dependencies": {
                            "cannbot-dsl": {"spec": "==0.8.0", "arch": ["arch99"]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "arch22/arch35"):
                resolve_python_dependencies("9.2.0", "3510", source_root=tmp_path)


class PythonDependencyCheckTest(unittest.TestCase):
    def test_dep_check_matching_version_no_warning(self):
        manifest = _sample_manifest()
        for installed in ("0.8.5", "0.8.5+git1234"):
            with self.subTest(installed=installed):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    issues = dep_check.check_python_dependencies(
                        manifest,
                        version_getter=lambda pkg, _imp=None, ver=installed: (
                            ver if pkg == "cannbot-dsl" else None
                        ),
                    )
                self.assertEqual(issues, [])
                self.assertEqual(caught, [])

    def test_dep_check_mismatched_version_warns(self):
        manifest = _sample_manifest()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            issues = dep_check.check_python_dependencies(
                manifest,
                version_getter=lambda pkg, _imp=None: (
                    "0.7.0" if pkg == "cannbot-dsl" else None
                ),
            )
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["status"], "mismatch")
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, UserWarning)
        message = str(caught[0].message)
        self.assertIn("cannbot-dsl", message)
        self.assertIn("installed 0.7.0", message)
        self.assertIn("expected ==0.8.5", message)
        self.assertIn("CANN 9.2.0, arch 3510", message)
        self.assertIn("Affected operators may fail to load", message)
        self.assertIn("Required by arch35 *_dsl operators", message)
        self.assertIn("pip install 'cannbot-dsl==0.8.5'", message)

    def test_dep_check_missing_package_respects_warn_if_missing(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            issues = dep_check.check_python_dependencies(
                _sample_manifest(warn_if_missing=True),
                version_getter=lambda _pkg, _imp=None: None,
            )
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["status"], "missing")
        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        self.assertIn("not installed, expected ==0.8.5", message)
        self.assertIn("Required by arch35 *_dsl operators", message)
        self.assertIn("pip install 'cannbot-dsl==0.8.5'", message)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            issues = dep_check.check_python_dependencies(
                _sample_manifest(warn_if_missing=False),
                version_getter=lambda _pkg, _imp=None: None,
            )
        self.assertEqual(issues, [])
        self.assertEqual(caught, [])

    def test_fallback_version_matches(self):
        cases = (
            ("0.8.0", "==0.8.0", True),
            ("0.8.0+local", "==0.8.0", True),
            ("0.8.1", "==0.8.0", False),
            ("0.8.1", "==0.8.*", True),
            ("0.8.0rc1", "==0.8.*", True),
            ("0.8.1", "!=0.8.*", False),
            ("0.9.0", "!=0.8.*", True),
            ("0.8.0rc1", "==0.8.0", False),
            ("0.8.0rc1", ">=0.8.0", False),
            ("0.8.0rc1", "<0.8.0", True),
            ("0.8.0.dev0", "==0.8.0", False),
            ("0.8.0.dev0", "<0.8.0rc1", True),
            ("0.8.0.post1", "==0.8.0", False),
            ("0.8.0.post1", ">0.8.0", True),
            ("0.8.2", ">=0.8.0,<0.9.0", True),
            ("0.9.0", ">=0.8.0,<0.9.0", False),
            ("0.8.5", "~=0.8.0", True),
            ("0.8.0rc1", "~=0.8.0", False),
            ("0.9.0", "~=0.8.0", False),
            ("0.9.0.dev0", "~=0.8.0", False),
        )
        for installed, spec, expected in cases:
            with self.subTest(installed=installed, spec=spec):
                self.assertIs(
                    dep_check._fallback_version_matches(installed, spec), expected
                )

    def test_dep_check_malformed_spec_warns_without_raising(self):
        manifest = {
            "schema_version": 1,
            "cann_version": "9.2.0",
            "arch_version": "3510",
            "python_dependencies": {
                "cannbot-dsl": {"spec": "not-a-valid-spec"},
            },
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            issues = dep_check.check_python_dependencies(
                manifest,
                version_getter=lambda pkg, _imp=None: (
                    "0.8.0" if pkg == "cannbot-dsl" else None
                ),
            )
        self.assertEqual(issues, [])
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, UserWarning)
        self.assertIn("invalid Python dependency specifier", str(caught[0].message))

    def test_import_sgl_kernel_npu_warns_on_cannbot_dsl_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = Path(tmp_dir) / "sgl_kernel_npu"
            pkg_dir.mkdir()
            src_pkg = PACKAGE_ROOT / "sgl_kernel_npu"
            (pkg_dir / "__init__.py").write_text(
                (src_pkg / "__init__.py").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (pkg_dir / "_dep_check.py").write_text(
                (src_pkg / "_dep_check.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (pkg_dir / "_build_manifest.json").write_text(
                json.dumps(_sample_manifest()), encoding="utf-8"
            )

            fake_torch = ModuleType("torch")
            fake_ops = ModuleType("torch.ops")
            fake_ops.load_library = lambda _path: None
            fake_torch.ops = fake_ops
            fake_torch_npu = ModuleType("torch_npu")

            def _fake_version(name):
                if name in ("cannbot-dsl", "cannbot_dsl", "cannbotdsl"):
                    return "0.7.0"
                raise importlib.metadata.PackageNotFoundError(name)

            module_name = "_sgl_test_pkg_import"
            spec = importlib.util.spec_from_file_location(
                module_name,
                pkg_dir / "__init__.py",
                submodule_search_locations=[str(pkg_dir)],
            )
            module = importlib.util.module_from_spec(spec)
            with patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "torch_npu": fake_torch_npu,
                    module_name: module,
                },
            ), patch.object(importlib.metadata, "version", side_effect=_fake_version):
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        spec.loader.exec_module(module)
                finally:
                    for key in list(sys.modules):
                        if key == module_name or key.startswith(module_name + "."):
                            sys.modules.pop(key, None)

            self.assertEqual(len(caught), 1)
            self.assertIs(caught[0].category, UserWarning)
            self.assertIn("cannbot-dsl: installed 0.7.0", str(caught[0].message))


if __name__ == "__main__":
    unittest.main()
