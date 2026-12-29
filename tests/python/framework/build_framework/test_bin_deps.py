"""Exercise --bin_deps validation, remote binary loading and source fallback on CPU."""

import contextlib
import hashlib
import importlib.util
import io
import os
import stat
import sys
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("bin_deps_entry", ROOT / "setup.py")
entry = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", sys.path.copy()):
    SPEC.loader.exec_module(entry)
    from build_tools import third_party as tp

BASE = ["--arch-version", "3510"]
HARDWARE = "Ascend910"
VENDOR = "vendor_test"


def _config(
    name="sgl_ops_transformer",
    builder="ops_transformer",
    python_bindings=False,
):
    return {
        "name": name,
        "builder": builder,
        "commit": "a" * 40,
        "cann_version": "9.2.0",
        "arch_version": "2201",
        "python_bindings": python_bindings,
    }


def _stem(item):
    return tp.artifact_stem(item, HARDWARE)


def _write_zip(target, files=(), symlinks=(), directories=()):
    with zipfile.ZipFile(target, "w") as archive:
        for name in directories:
            archive.writestr(zipfile.ZipInfo(name), b"")
        for name, data in files:
            archive.writestr(name, data)
        for name, link in symlinks:
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, link)
    return target


def _entries(
    item,
    *,
    wheel="flat",
    license_data=b"MIT",
    vendor_count=1,
):
    stem = _stem(item)
    files = []
    for index in range(vendor_count):
        vendor = VENDOR if index == 0 else f"vendor_extra_{index}"
        files.append((f"{stem}/vendors/{vendor}/op_api/lib.so", b"lib"))
    if license_data is not None:
        files.append((f"{stem}/LICENSE", license_data))
    if wheel == "flat":
        files.append((f"{stem}/sgl_ops_transformer-0.1.0-py3-none-any.whl", b"whl"))
    elif wheel == "nested":
        files.append(
            (
                f"{stem}/source/ops/ascendc/torch_ops_extension/dist/"
                "sgl_cann_recipes_infer-0.1.0-py3-none-any.whl",
                b"whl",
            )
        )
    elif wheel == "double":
        files.append((f"{stem}/a-0.1.0-py3-none-any.whl", b"a"))
        files.append((f"{stem}/b-0.1.0-py3-none-any.whl", b"b"))
    return files


def _local_archive(root, item, **kwargs):
    stem = _stem(item)
    path = Path(root) / (stem + ".zip")
    _write_zip(path, _entries(item, **kwargs))
    return path, stem


class BinDepsArgumentsTest(unittest.TestCase):
    def _rejected(self, argv, message):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                entry.arguments(argv)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_accepts_all(self):
        args = entry.arguments(BASE + ["--bin_deps", "all"])
        self.assertEqual(args.bin_deps, ("all",))

    def test_accepts_comma_separated_module_names_and_alias(self):
        args = entry.arguments(
            BASE
            + [
                "--bin-deps",
                " sgl_ops_transformer , sgl_ops_transformer_dsv4 ",
            ]
        )
        self.assertEqual(
            args.bin_deps, ("sgl_ops_transformer", "sgl_ops_transformer_dsv4")
        )

    def test_rejects_conflict_with_without_third_party(self):
        for argv in (
            BASE + ["--without-third-party", "--bin_deps", "all"],
            BASE + ["--without-third-party", "--bin_deps", "all", "--plan"],
        ):
            with self.subTest(argv=argv):
                self._rejected(
                    argv, "--bin_deps requires third-party dependencies to be built"
                )

    def test_rejects_non_wheel_artifact(self):
        self._rejected(
            BASE + ["--artifact", "run", "--bin_deps", "all"],
            "--bin_deps requires --artifact wheel",
        )

    def test_rejects_invalid_specs(self):
        for spec in ("", "a,,b", "UPPER", "a,a", "a b", "1abc"):
            with self.subTest(spec=spec):
                self._rejected(
                    BASE + ["--bin_deps", spec],
                    "--bin_deps requires distinct, nonempty module names",
                )
        self._rejected(
            BASE + ["--bin_deps", "all,sgl_ops_transformer"],
            "--bin_deps 'all' cannot be combined with module names",
        )

    def test_rejects_empty_plan(self):
        root = Path(tempfile.mkdtemp())
        with (
            patch.object(entry, "PROJECT_ROOT", root),
            patch.object(tp, "detect_cann_version", return_value="9.2.0"),
            patch.object(tp, "resolve_plan", return_value=[]),
            patch.object(tp, "resolve_python_dependencies", return_value={}),
        ):
            with self.assertRaisesRegex(
                ValueError, "--bin_deps requires third-party dependencies"
            ):
                entry.main(BASE + ["--bin_deps", "all"])

    def test_rejects_unknown_module_name(self):
        root = Path(tempfile.mkdtemp())
        plan = [{"name": "sgl_ops_transformer"}]
        with (
            patch.object(entry, "PROJECT_ROOT", root),
            patch.object(tp, "detect_cann_version", return_value="9.2.0"),
            patch.object(tp, "resolve_plan", return_value=plan),
            patch.object(tp, "resolve_python_dependencies", return_value={}),
        ):
            with self.assertRaisesRegex(ValueError, "names not in this build plan"):
                entry.main(BASE + ["--bin_deps", "missing"])


class ExtractBinaryTest(unittest.TestCase):
    def test_strips_stem_directory_and_ignores_directory_members(self):
        stem = "pkg-abc"
        root = Path(tempfile.mkdtemp())
        archive_path = _write_zip(
            root / "archive.zip",
            files=[
                (f"{stem}/vendors/{VENDOR}/op_api/lib.so", b"lib"),
                (f"{stem}/LICENSE", b"MIT"),
                (f"{stem}/pkg-0.1.0.whl", b"whl"),
            ],
            directories=[f"{stem}/", f"{stem}/vendors/"],
        )
        destination = root / "destination"
        destination.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            tp._extract_binary(archive, destination, stem)
        self.assertEqual(
            (destination / "vendors" / VENDOR / "op_api" / "lib.so").read_bytes(),
            b"lib",
        )
        self.assertEqual((destination / "LICENSE").read_bytes(), b"MIT")
        self.assertEqual((destination / "pkg-0.1.0.whl").read_bytes(), b"whl")
        self.assertFalse((destination / stem).exists())

    def test_rejects_invalid_members(self):
        stem = "pkg-abc"
        names = (
            "/absolute/file",
            f"{stem}/../escape",
            "../outside",
            "other-root/file",
            stem,
        )
        for name in names:
            with self.subTest(name=name):
                root = Path(tempfile.mkdtemp())
                archive_path = _write_zip(root / "archive.zip", files=[(name, b"x")])
                destination = root / "destination"
                destination.mkdir()
                with zipfile.ZipFile(archive_path) as archive:
                    with self.assertRaisesRegex(
                        ValueError, "Unexpected binary archive member"
                    ):
                        tp._extract_binary(archive, destination, stem)

    def test_rejects_external_symlink(self):
        stem = "pkg-abc"
        root = Path(tempfile.mkdtemp())
        archive_path = _write_zip(
            root / "archive.zip",
            symlinks=[(f"{stem}/vendors/{VENDOR}/evil.so", "../../../outside.so")],
        )
        destination = root / "destination"
        destination.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            with self.assertRaisesRegex(ValueError, "External binary archive symlink"):
                tp._extract_binary(archive, destination, stem)

    @unittest.skipUnless(os.name == "posix", "symlink creation requires POSIX")
    def test_recreates_internal_symlink(self):
        stem = "pkg-abc"
        root = Path(tempfile.mkdtemp())
        archive_path = _write_zip(
            root / "archive.zip",
            files=[(f"{stem}/vendors/{VENDOR}/lib.so", b"lib")],
            symlinks=[(f"{stem}/vendors/{VENDOR}/alias.so", "lib.so")],
        )
        destination = root / "destination"
        destination.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            tp._extract_binary(archive, destination, stem)
        alias = destination / "vendors" / VENDOR / "alias.so"
        self.assertTrue(alias.is_symlink())
        self.assertEqual(alias.read_bytes(), b"lib")


class LoadRemoteTest(unittest.TestCase):
    @contextlib.contextmanager
    def _remote_env(self, *, urlopen=None):
        adapter = Mock()
        patches = [
            patch.object(tp, "architecture", return_value={"provider": HARDWARE}),
            patch.object(tp, "get_adapter", return_value=adapter),
            contextlib.redirect_stdout(io.StringIO()),
        ]
        if urlopen is not None:
            patches.append(patch.object(tp.urllib.request, "urlopen", **urlopen))
        with contextlib.ExitStack() as stack:
            for context in patches:
                stack.enter_context(context)
            yield adapter

    def test_uses_local_archive_without_download(self):
        root = Path(tempfile.mkdtemp())
        item = _config(python_bindings=True)
        _local_archive(root, item)
        with self._remote_env(
            urlopen={"side_effect": AssertionError("unexpected download")}
        ) as adapter:
            result = tp._load_remote(item, root)
        self.assertIsNotNone(result)
        self.assertTrue(result["binary"])
        directory = root / "sgl_ops_transformer-bin_deps"
        self.assertEqual(result["vendor"], directory / "vendors" / VENDOR)
        self.assertEqual(result["license"], directory / "LICENSE")
        self.assertEqual(
            result["wheel"],
            directory / "sgl_ops_transformer-0.1.0-py3-none-any.whl",
        )
        adapter.inspect_vendor.assert_called_once_with(result["vendor"], item)

    def test_reuses_deterministic_directory_and_clears_it(self):
        root = Path(tempfile.mkdtemp())
        item = _config()
        _, stem = _local_archive(root, item)
        directory = root / "sgl_ops_transformer-bin_deps"
        directory.mkdir()
        (directory / "stale.txt").write_text("stale")
        with self._remote_env(
            urlopen={"side_effect": AssertionError("unexpected download")}
        ):
            first = tp._load_remote(item, root)
        self.assertIsNotNone(first)
        self.assertFalse((directory / "stale.txt").exists())
        (directory / "stale2.txt").write_text("stale")
        with self._remote_env(
            urlopen={"side_effect": AssertionError("unexpected download")}
        ):
            second = tp._load_remote(item, root)
        self.assertIsNotNone(second)
        self.assertFalse((directory / "stale2.txt").exists())
        self.assertEqual(
            sorted(path.name for path in root.iterdir()),
            sorted([directory.name, stem + ".zip"]),
        )

    def test_accepts_nested_wheel_layout(self):
        root = Path(tempfile.mkdtemp())
        item = _config(
            name="sgl_cann_recipes_infer",
            builder="cann_recipes_infer",
            python_bindings=True,
        )
        _local_archive(root, item, wheel="nested")
        with self._remote_env(
            urlopen={"side_effect": AssertionError("unexpected download")}
        ):
            result = tp._load_remote(item, root)
        self.assertIsNotNone(result)
        self.assertEqual(
            result["wheel"],
            root
            / "sgl_cann_recipes_infer-bin_deps"
            / "source/ops/ascendc/torch_ops_extension/dist"
            / "sgl_cann_recipes_infer-0.1.0-py3-none-any.whl",
        )

    def test_python_bindings_false_does_not_require_wheel(self):
        root = Path(tempfile.mkdtemp())
        item = _config(python_bindings=False)
        _local_archive(root, item, wheel=None)
        with self._remote_env(
            urlopen={"side_effect": AssertionError("unexpected download")}
        ):
            result = tp._load_remote(item, root)
        self.assertIsNotNone(result)
        self.assertIsNone(result["wheel"])

    def test_download_success_publishes_local_archive(self):
        root = Path(tempfile.mkdtemp())
        item = _config(python_bindings=True)
        buffer = io.BytesIO()
        _write_zip(buffer, _entries(item))
        payload = buffer.getvalue()
        download_requests = []

        def respond(request, timeout=None):
            download_requests.append(request)
            return io.BytesIO(payload)

        with self._remote_env(urlopen={"side_effect": respond}):
            result = tp._load_remote(item, root)
        self.assertIsNotNone(result)
        self.assertTrue(result["binary"])
        stem = _stem(item)
        self.assertEqual(len(download_requests), 1)
        self.assertEqual(download_requests[0].full_url, tp._BINARY_ROOT + stem + ".zip")
        local_archive = root / (stem + ".zip")
        self.assertTrue(local_archive.is_file())
        self.assertEqual(local_archive.read_bytes(), payload)

        with self._remote_env(
            urlopen={"side_effect": AssertionError("unexpected download")}
        ):
            cached = tp._load_remote(item, root)
        self.assertIsNotNone(cached)
        self.assertTrue(cached["binary"])

    def test_download_failure_returns_none(self):
        root = Path(tempfile.mkdtemp())
        item = _config()
        with self._remote_env(
            urlopen={"side_effect": urllib.error.URLError("offline")}
        ):
            result = tp._load_remote(item, root)
        self.assertIsNone(result)
        self.assertFalse((root / "sgl_ops_transformer-bin_deps").exists())
        self.assertFalse((root / (_stem(item) + ".zip")).exists())

    def test_invalid_archive_returns_none_and_cleans_directory(self):
        root = Path(tempfile.mkdtemp())
        item = _config()
        (root / (_stem(item) + ".zip")).write_bytes(b"not a zip")
        with self._remote_env():
            result = tp._load_remote(item, root)
        self.assertIsNone(result)
        self.assertFalse((root / "sgl_ops_transformer-bin_deps").exists())

    def test_incomplete_archives_return_none_and_clean_directory(self):
        cases = (
            ("missing vendors", dict(files=[("LICENSE", None)])),
            ("missing license", dict(license_data=None)),
            ("empty license", dict(license_data=b"")),
            ("missing wheel", dict(wheel=None)),
            ("multiple wheels", dict(wheel="double")),
            ("multiple vendors", dict(vendor_count=2)),
        )
        for name, options in cases:
            with self.subTest(name=name):
                root = Path(tempfile.mkdtemp())
                item = _config(
                    python_bindings=(name not in ("missing license", "empty license"))
                )
                if name == "missing vendors":
                    stem = _stem(item)
                    _write_zip(
                        root / (stem + ".zip"),
                        [(f"{stem}/LICENSE", b"MIT")],
                    )
                elif name in ("missing license", "empty license"):
                    _local_archive(root, item, wheel=None, **options)
                else:
                    _local_archive(root, item, **options)
                with self._remote_env():
                    result = tp._load_remote(item, root)
                self.assertIsNone(result)
                self.assertFalse((root / "sgl_ops_transformer-bin_deps").exists())

    def test_external_symlink_archive_returns_none(self):
        root = Path(tempfile.mkdtemp())
        item = _config()
        stem = _stem(item)
        _write_zip(
            root / (stem + ".zip"),
            symlinks=[(f"{stem}/vendors/{VENDOR}/evil.so", "../../../outside.so")],
        )
        with self._remote_env():
            result = tp._load_remote(item, root)
        self.assertIsNone(result)
        self.assertFalse((root / "sgl_ops_transformer-bin_deps").exists())

    @unittest.skipUnless(os.name == "posix", "symlink creation requires POSIX")
    def test_internal_symlink_archive_is_loaded(self):
        root = Path(tempfile.mkdtemp())
        item = _config()
        stem = _stem(item)
        _write_zip(
            root / (stem + ".zip"),
            files=[
                (f"{stem}/vendors/{VENDOR}/lib.so", b"lib"),
                (f"{stem}/LICENSE", b"MIT"),
            ],
            symlinks=[(f"{stem}/vendors/{VENDOR}/alias.so", "lib.so")],
        )
        with self._remote_env():
            result = tp._load_remote(item, root)
        self.assertIsNotNone(result)
        alias = result["vendor"] / "alias.so"
        self.assertTrue(alias.is_symlink())
        self.assertEqual(alias.read_bytes(), b"lib")


@unittest.skipUnless(sys.platform.startswith("linux"), "third-party builds need Linux")
class BuildDependenciesTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def _built_result(self, item):
        directory = self.root / "build/third_party" / (item["name"] + "-source")
        vendor = directory / "installed/vendors" / VENDOR
        (vendor / "op_api").mkdir(parents=True)
        (vendor / "op_api/lib.so").write_bytes(b"lib")
        license_path = directory / "source/LICENSE"
        license_path.parent.mkdir(parents=True)
        license_path.write_text("MIT")
        return {
            "config": item,
            "vendor": vendor,
            "wheel": None,
            "license": license_path,
        }

    def _binary_result(self, item):
        return {
            "config": item,
            "vendor": self.root / "binary/vendors" / VENDOR,
            "wheel": None,
            "license": self.root / "binary/LICENSE",
            "binary": True,
        }

    def _cached_records(self):
        return list((self.root / "build/third_party/cache").glob("*.json"))

    def test_remote_binary_skips_source_build_and_cache_record(self):
        item = _config()
        binary = self._binary_result(item)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("f" * 64, {"schema": 1}),
            ),
            patch.object(tp, "_load_remote", return_value=binary) as load_remote,
            patch.object(
                tp,
                "_build_dependency",
                side_effect=AssertionError("source build should be skipped"),
            ),
        ):
            results = tp.build_dependencies([item], self.root, bin_deps=True)
        self.assertEqual(results, [binary])
        self.assertTrue(results[0]["binary"])
        load_remote.assert_called_once_with(
            item, self.root / "build/third_party", self.root
        )
        self.assertEqual(self._cached_records(), [])

    def test_remote_binary_failure_falls_back_to_source_build(self):
        item = _config()
        built = self._built_result(item)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("f" * 64, {"schema": 1}),
            ),
            patch.object(tp, "_load_remote", return_value=None) as load_remote,
            patch.object(
                tp, "_build_dependency", return_value=built
            ) as build_dependency,
        ):
            results = tp.build_dependencies([item], self.root, bin_deps=True)
        self.assertEqual(results, [built])
        self.assertNotIn("binary", results[0])
        load_remote.assert_called_once_with(
            item, self.root / "build/third_party", self.root
        )
        build_dependency.assert_called_once_with(item, self.root / "build/third_party")
        records = self._cached_records()
        self.assertEqual(len(records), 1)

    def test_download_failure_falls_back_to_source_build(self):
        item = _config()
        built = self._built_result(item)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("e" * 64, {"schema": 1}),
            ),
            patch.object(tp, "architecture", return_value={"provider": HARDWARE}),
            patch.object(
                tp.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("offline"),
            ),
            patch.object(tp, "get_adapter", return_value=Mock()),
            patch.object(
                tp, "_build_dependency", return_value=built
            ) as build_dependency,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            results = tp.build_dependencies([item], self.root, bin_deps=True)
        self.assertEqual(results, [built])
        build_dependency.assert_called_once_with(item, self.root / "build/third_party")
        stem = _stem(item)
        self.assertFalse((self.root / "build/third_party" / (stem + ".zip")).exists())
        self.assertFalse(
            (self.root / "build/third_party/sgl_ops_transformer-bin_deps").exists()
        )
        self.assertEqual(len(self._cached_records()), 1)

    def test_default_bin_deps_builds_every_module_from_source(self):
        item = _config()
        built = self._built_result(item)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("d" * 64, {"schema": 1}),
            ),
            patch.object(
                tp,
                "_load_remote",
                side_effect=AssertionError("remote binary should not be tried"),
            ),
            patch.object(tp, "_build_dependency", return_value=built),
        ):
            results = tp.build_dependencies([item], self.root)
        self.assertEqual(results, [built])
        self.assertEqual(len(self._cached_records()), 1)

    def test_bin_deps_list_only_downloads_selected_modules(self):
        selected = _config()
        other = _config(
            name="sgl_cann_recipes_infer",
            builder="cann_recipes_infer",
        )
        binary = self._binary_result(selected)
        built = self._built_result(other)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                side_effect=lambda item: (
                    hashlib.sha256(item["name"].encode()).hexdigest(),
                    {"schema": 1},
                ),
            ),
            patch.object(tp, "_load_remote", return_value=binary) as load_remote,
            patch.object(tp, "_build_dependency", return_value=built) as build,
        ):
            results = tp.build_dependencies(
                [selected, other],
                self.root,
                bin_deps={"sgl_ops_transformer"},
            )
        self.assertEqual(results, [binary, built])
        load_remote.assert_called_once_with(
            selected, self.root / "build/third_party", self.root
        )
        build.assert_called_once_with(other, self.root / "build/third_party")

    def test_bin_deps_all_skips_unsupported_builder(self):
        item = _config(name="sgl_custom", builder="custom_builder")
        built = self._built_result(item)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("c" * 64, {"schema": 1}),
            ),
            patch.object(
                tp,
                "_load_remote",
                side_effect=AssertionError("unsupported builder must not use remote"),
            ),
            patch.object(tp, "_build_dependency", return_value=built),
        ):
            results = tp.build_dependencies([item], self.root, bin_deps=True)
        self.assertEqual(results, [built])

    def test_source_build_is_reused_from_cache_on_next_run(self):
        item = _config()
        built = self._built_result(item)
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("b" * 64, {"schema": 1}),
            ),
            patch.object(tp, "_build_dependency", return_value=built),
        ):
            first = tp.build_dependencies([item], self.root)
        self.assertEqual(first, [built])

        adapter = Mock()
        with (
            patch.object(
                tp,
                "build_fingerprint",
                return_value=("b" * 64, {"schema": 1}),
            ),
            patch.object(tp, "get_adapter", return_value=adapter),
            patch.object(
                tp,
                "_build_dependency",
                side_effect=AssertionError("cache hit should not rebuild"),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            second = tp.build_dependencies([item], self.root)
        self.assertEqual(second[0]["vendor"], built["vendor"])
        self.assertEqual(second[0]["license"], built["license"])
        adapter.inspect_vendor.assert_called_once_with(built["vendor"], item)


if __name__ == "__main__":
    unittest.main()
