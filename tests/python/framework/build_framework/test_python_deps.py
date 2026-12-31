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
    from build_tools.torch_wheel import setup_refactor, wheel_python_requirements

_DEP_CHECK_PATH = PACKAGE_ROOT / "sgl_kernel_npu" / "_dep_check.py"
_dep_check_spec = importlib.util.spec_from_file_location(
    "_sgl_test_dep_check", _DEP_CHECK_PATH
)
dep_check = importlib.util.module_from_spec(_dep_check_spec)
_dep_check_spec.loader.exec_module(dep_check)


def _sample_manifest(*, warn_if_missing=True):
    deps = resolve_python_dependencies("9.2.0", "3510", source_root=PROJECT_ROOT)
    deps = {"cannbot-dsl": dict(deps["cannbot-dsl"], warn_if_missing=warn_if_missing)}
    return {
        "schema_version": 1,
        "cann_version": "9.2.0",
        "arch_version": "3510",
        "python_dependencies": deps,
    }


class PythonDependencyProfileTest(unittest.TestCase):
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

    def test_resolve_python_deps_arch35_includes_expected_packages(self):
        expected_names = [
            "batch-invariant-ops",
            "cannbot-dsl",
            "einops",
            "memfabric-hybrid",
            "tilelang",
            "triton-ascend",
        ]
        for version in ("9.2.0", "9.3.0", "9.3.0-beta.2"):
            with self.subTest(version=version):
                deps = resolve_python_dependencies(
                    version, "3510", source_root=PROJECT_ROOT
                )
                self.assertEqual(list(deps), expected_names)
                dsl_rule = deps["cannbot-dsl"]
                self.assertEqual(dsl_rule["spec"], "==0.8.5")
                self.assertEqual(dsl_rule["install"], "required")
                self.assertEqual(dsl_rule["import_name"], "cannbotdsl")
                self.assertIs(dsl_rule["check_on_import"], True)
                self.assertIs(dsl_rule["warn_if_missing"], True)
                self.assertIn("cannbot-dsl==0.8.5", dsl_rule["description"])

                triton_rule = deps["triton-ascend"]
                self.assertEqual(triton_rule["spec"], "==3.6.0.post3")
                self.assertEqual(triton_rule["install"], "required")
                self.assertNotIn("import_name", triton_rule)
                self.assertNotIn("urls", triton_rule)

                self.assertEqual(deps["einops"]["install"], "required")
                self.assertEqual(deps["tilelang"]["spec"], ">=0.1.15")
                self.assertEqual(deps["tilelang"]["install"], "required")

                self.assertEqual(deps["memfabric-hybrid"]["install"], "optional")
                self.assertEqual(deps["memfabric-hybrid"]["extra"], "memfabric")
                self.assertIn("urls", deps["memfabric-hybrid"])
                self.assertIs(deps["memfabric-hybrid"]["warn_if_missing"], False)

                self.assertEqual(deps["batch-invariant-ops"]["install"], "none")
                self.assertNotIn("extra", deps["batch-invariant-ops"])
                self.assertNotIn("urls", deps["batch-invariant-ops"])
                self.assertIs(deps["batch-invariant-ops"]["warn_if_missing"], True)
                self.assertIn(
                    "https://github.com/sgl-project/sgl-kernel-npu/blob/main/"
                    "docs/api/en/operators/batch_invariant/installation.md",
                    deps["batch-invariant-ops"]["description"],
                )

    def test_resolve_python_deps_arch22_excludes_arch35_only_packages(self):
        expected_names = [
            "batch-invariant-ops",
            "einops",
            "memfabric-hybrid",
            "triton-ascend",
        ]
        for version in ("9.2.0", "9.3.0"):
            with self.subTest(version=version):
                deps = resolve_python_dependencies(
                    version, "2201", source_root=PROJECT_ROOT
                )
                self.assertEqual(list(deps), expected_names)
                self.assertNotIn("cannbot-dsl", deps)
                self.assertNotIn("tilelang", deps)
                self.assertEqual(deps["triton-ascend"]["install"], "required")
                self.assertNotIn("urls", deps["triton-ascend"])
                self.assertEqual(deps["einops"]["install"], "required")
                self.assertEqual(deps["memfabric-hybrid"]["install"], "optional")
                self.assertEqual(deps["batch-invariant-ops"]["install"], "none")

    def test_resolve_python_deps_empty_when_not_applicable(self):
        cases = (
            ("9.1.0", "2201"),
            ("9.1.0", "3510"),
            ("9.9.9", "3510"),
        )
        for version, arch in cases:
            with self.subTest(version=version, arch=arch):
                deps = resolve_python_dependencies(
                    version, arch, source_root=PROJECT_ROOT
                )
                self.assertEqual(deps, {})

    def test_resolve_python_deps_validates_schema(self):
        invalid_cases = (
            (
                {"cannbot-dsl": {"spec": "not-a-spec"}},
                "Invalid Python dependency version specifier",
            ),
            (
                {"cannbot-dsl": {"spec": "==0.8.0", "arch": ["arch99"]}},
                "arch22/arch35",
            ),
            (
                {"cannbot-dsl": {"spec": "==0.8.0", "install": "always"}},
                "install must be one of",
            ),
            (
                {"tilelang": {"spec": "==0.1.16", "install": "optional"}},
                "valid non-'all' extra name",
            ),
            (
                {
                    "tilelang": {
                        "spec": "==0.1.16",
                        "install": "optional",
                        "extra": "all",
                    }
                },
                "valid non-'all' extra name",
            ),
            (
                {
                    "cannbot-dsl": {
                        "spec": "==0.8.0",
                        "install": "required",
                        "extra": "dsl",
                    }
                },
                "extra is only allowed",
            ),
            (
                {"torch-npu": {"spec": "==2.13.0", "install": "required"}},
                "pinned automatically",
            ),
            (
                {"temp-pkg": {"spec": "==1.0.0", "urls": {}}},
                "non-empty string mapping",
            ),
            (
                {
                    "temp-pkg": {
                        "spec": "==1.0.0",
                        "urls": {"arm64": "https://example.com/a.whl"},
                    }
                },
                "Invalid python_deps urls key",
            ),
            (
                {
                    "temp-pkg": {
                        "spec": "==1.0.0",
                        "urls": {"any": "ftp://example.com/a.whl"},
                    }
                },
                "Invalid python_deps URL",
            ),
            (
                {
                    "temp-pkg": {
                        "spec": "==1.0.0",
                        "urls": {"aarch64": "https://example.com/{bad}.whl"},
                    }
                },
                "Unsupported URL placeholder",
            ),
            (
                {"pkg": {"spec": "==1.0.0", "by_arch": {}}},
                "by_arch must be a non-empty mapping",
            ),
            (
                {
                    "pkg": {
                        "spec": "==1.0.0",
                        "by_arch": {"arch99": {"spec": "==2.0.0"}},
                    }
                },
                "Invalid by_arch key",
            ),
            (
                {
                    "pkg": {
                        "spec": "==1.0.0",
                        "arch": ["arch22"],
                        "by_arch": {"arch35": {"spec": "==2.0.0"}},
                    }
                },
                "not listed in arch",
            ),
            (
                {
                    "pkg": {
                        "spec": "==1.0.0",
                        "by_arch": {"arch22": {"arch": ["arch22"]}},
                    }
                },
                "cannot contain 'arch' or 'by_arch'",
            ),
            (
                {
                    "pkg": {
                        "arch": ["arch22", "arch35"],
                        "by_arch": {
                            "arch22": {"spec": "bad-spec"},
                            "arch35": {"spec": "==2.0.0"},
                        },
                    }
                },
                "Invalid Python dependency version specifier",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            profile_dir = tmp_path / "third_party" / "profiles" / "cann-9.2.0"
            profile_dir.mkdir(parents=True)
            config_path = profile_dir / "python_deps.json"

            for dependencies, error_pattern in invalid_cases:
                with self.subTest(error_pattern=error_pattern):
                    config_path.write_text(
                        json.dumps(
                            {
                                "schema_version": 1,
                                "dependencies": dependencies,
                            }
                        ),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        resolve_python_dependencies(
                            "9.2.0", "3510", source_root=tmp_path
                        )

    def test_wheel_python_requirements_and_setup_refactor(self):
        manifest = {
            "python_dependencies": {
                "cannbot-dsl": {"spec": "==0.8.0", "install": "required"},
                "triton-ascend": {"spec": "==3.6.0.post3", "install": "required"},
                "tilelang": {
                    "spec": "==0.1.16",
                    "install": "optional",
                    "extra": "tilelang",
                },
                "memfabric-hybrid": {"spec": "==1.5.0", "install": "none"},
            }
        }
        required, extras = wheel_python_requirements(manifest)
        self.assertEqual(required, ["cannbot-dsl==0.8.0", "triton-ascend==3.6.0.post3"])
        self.assertEqual(
            extras,
            {
                "tilelang": ["tilelang==0.1.16"],
                "all": ["tilelang==0.1.16"],
            },
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            staged = Path(tmp_dir) / "package" / "sgl_kernel_npu"
            (staged / "lib").mkdir(parents=True)
            (staged / "lib" / "libsgl_kernel_npu.so").write_bytes(b"ELF")
            (staged / "_build_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            fake_torch = ModuleType("torch")
            fake_torch.__version__ = "2.13.0+cpu"
            fake_torch_npu = ModuleType("torch_npu")
            fake_torch_npu.__version__ = "2.13.0+git1234"
            captured = {}

            import setuptools

            with (
                patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "torch_npu": fake_torch_npu},
                ),
                patch.object(
                    setuptools, "setup", side_effect=lambda **kw: captured.update(kw)
                ),
            ):
                setup_refactor(staged)

        self.assertEqual(
            captured["install_requires"],
            [
                "torch==2.13.0",
                "torch_npu==2.13.0",
                "cannbot-dsl==0.8.0",
                "triton-ascend==3.6.0.post3",
            ],
        )
        self.assertEqual(
            captured["extras_require"],
            {
                "tilelang": ["tilelang==0.1.16"],
                "all": ["tilelang==0.1.16"],
            },
        )

    def test_wheel_python_requirements_resolves_direct_urls(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            profile_dir = tmp_path / "third_party" / "profiles" / "cann-9.2.0"
            profile_dir.mkdir(parents=True)
            (profile_dir / "python_deps.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dependencies": {
                            "example-temp-pkg": {
                                "spec": "==1.0.0",
                                "install": "required",
                                "urls": {
                                    "cp312-aarch64": (
                                        "https://example.com/override-cp312-aarch64.whl"
                                    ),
                                    "aarch64": (
                                        "https://example.com/example_temp_pkg-1.0.0-"
                                        "{pytag}-{pytag}-linux_{arch}.whl"
                                    ),
                                    "x86_64": (
                                        "https://example.com/example_temp_pkg-1.0.0-"
                                        "{pytag}-{pytag}-linux_{arch}.whl"
                                    ),
                                },
                            },
                            "pure-temp": {
                                "spec": "==0.1.0",
                                "install": "optional",
                                "extra": "temp",
                                "urls": {
                                    "any": (
                                        "https://example.com/"
                                        "pure_temp-0.1.0-py3-none-any.whl"
                                    )
                                },
                            },
                            "inspect-only": {
                                "spec": "==1.0.0",
                                "install": "none",
                                "urls": {"aarch64": "https://example.com/ignored.whl"},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            deps = resolve_python_dependencies("9.2.0", "3510", source_root=tmp_path)

        manifest = {"python_dependencies": deps}
        required, extras = wheel_python_requirements(
            manifest, machine="aarch64", pytag="cp312"
        )
        self.assertEqual(
            required,
            ["example-temp-pkg @ https://example.com/override-cp312-aarch64.whl"],
        )
        self.assertEqual(
            extras,
            {
                "temp": [
                    "pure-temp @ https://example.com/pure_temp-0.1.0-py3-none-any.whl"
                ],
                "all": [
                    "pure-temp @ https://example.com/pure_temp-0.1.0-py3-none-any.whl"
                ],
            },
        )

        required_x86, _ = wheel_python_requirements(
            manifest, machine="x86_64", pytag="cp311"
        )
        self.assertEqual(
            required_x86,
            [
                "example-temp-pkg @ https://example.com/"
                "example_temp_pkg-1.0.0-cp311-cp311-linux_x86_64.whl"
            ],
        )

        with self.assertRaisesRegex(ValueError, "No matching wheel URL"):
            wheel_python_requirements(
                {
                    "python_dependencies": {
                        "only-arm": {
                            "spec": "==1.0.0",
                            "install": "required",
                            "urls": {"aarch64": "https://example.com/a.whl"},
                        }
                    }
                },
                machine="x86_64",
                pytag="cp312",
            )

    def test_resolve_python_deps_by_arch_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile_dir = tmp_path / "third_party" / "profiles" / "cann-9.2.0"
            profile_dir.mkdir(parents=True)
            (profile_dir / "python_deps.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dependencies": {
                            "split-pkg": {
                                "arch": ["arch22", "arch35"],
                                "install": "required",
                                "check_on_import": True,
                                "warn_if_missing": True,
                                "by_arch": {
                                    "arch22": {
                                        "spec": "==1.0.0",
                                        "urls": {
                                            "aarch64": (
                                                "https://example.com/"
                                                "split_pkg-1.0.0-{pytag}-"
                                                "linux_{arch}.whl"
                                            )
                                        },
                                    },
                                    "arch35": {
                                        "spec": "==2.0.0",
                                    },
                                },
                            },
                            "clear-override": {
                                "spec": "==1.0.0",
                                "install": "optional",
                                "extra": "feat",
                                "urls": {"any": "https://example.com/a.whl"},
                                "by_arch": {
                                    "arch35": {
                                        "spec": "==1.5.0",
                                        "install": "required",
                                        "extra": None,
                                        "urls": None,
                                    }
                                },
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            deps_a3 = resolve_python_dependencies("9.2.0", "2201", source_root=tmp_path)
            deps_a5 = resolve_python_dependencies("9.2.0", "3510", source_root=tmp_path)

        self.assertEqual(deps_a3["split-pkg"]["spec"], "==1.0.0")
        self.assertIn("urls", deps_a3["split-pkg"])
        self.assertEqual(deps_a5["split-pkg"]["spec"], "==2.0.0")
        self.assertNotIn("urls", deps_a5["split-pkg"])

        req_a3, ext_a3 = wheel_python_requirements(
            {"python_dependencies": deps_a3}, machine="aarch64", pytag="cp312"
        )
        req_a5, ext_a5 = wheel_python_requirements(
            {"python_dependencies": deps_a5}, machine="aarch64", pytag="cp312"
        )
        self.assertEqual(
            req_a3,
            [
                "split-pkg @ https://example.com/"
                "split_pkg-1.0.0-cp312-linux_aarch64.whl"
            ],
        )
        self.assertEqual(
            ext_a3,
            {
                "feat": ["clear-override @ https://example.com/a.whl"],
                "all": ["clear-override @ https://example.com/a.whl"],
            },
        )
        self.assertEqual(req_a5, ["clear-override==1.5.0", "split-pkg==2.0.0"])
        self.assertEqual(ext_a5, {})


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
