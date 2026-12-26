"""Exercise the root packaging entry point without compiling or installing an SDK."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("kernel_package_entry", ROOT / "setup.py")
entry = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", sys.path.copy()):
    SPEC.loader.exec_module(entry)
    from build_tools import third_party, third_party_package, torch_wheel

BASE = ["--arch-version", "3510", "--jobs", "32"]
PARALLEL = ["--third-party-workers", "2", "--overlap-native"]


class PackageScheduleTest(unittest.TestCase):
    def setUp(self):
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        stack = contexts.enter_context
        stack(patch.object(sys, "path", [str(ROOT), *sys.path]))
        self.root = Path(stack(tempfile.TemporaryDirectory()))
        stack(patch.object(entry, "PROJECT_ROOT", self.root))
        self.sdk = stack(
            patch.object(third_party, "detect_cann_version", return_value="9.2.0")
        )
        self.deps = stack(patch.object(third_party, "build_dependencies"))
        self.package = stack(patch.object(third_party_package, "package_dependencies"))
        self.native = stack(patch.object(entry, "build_cann"))
        self.torch = stack(patch.object(torch_wheel, "build_torch"))
        self.wheel = stack(patch.object(torch_wheel, "build_wheel"))
        native_run = self.root / "native.run"
        native_run.write_bytes(b"RUN")
        self.native_result = SimpleNamespace(selection_kind="all", package=native_run)
        self.native.return_value = self.native_result
        self.wheel.return_value = self.root / "sgl_kernel_npu-test.whl"
        self.wheel.return_value.write_bytes(b"complete wheel")
        self.plan = third_party.resolve_plan("9.2.0", "3510", 32)
        self.python_deps = third_party.resolve_python_dependencies("9.2.0", "3510")

    def test_no_flags_keep_the_original_job_count_and_schedule(self):
        args = entry.arguments(["--arch-version", "3510"])
        self.assertEqual(args.jobs, 16)
        self.assertEqual(args.third_party_workers, 1)
        self.assertFalse(args.overlap_native)

    def test_ccache_option_is_resolved_and_passed_to_both_builds(self):
        with patch.object(
            entry, "resolve_ccache", return_value="/opt/ccache"
        ) as resolve:
            args = entry.arguments(BASE + ["--ccache"])
        resolve.assert_called_once_with("ccache")
        self.assertEqual(args.ccache, "/opt/ccache")

        with patch.object(entry, "resolve_ccache", return_value="/opt/ccache"):
            entry.main(BASE + ["--without-third-party", "--ccache", "/opt/ccache"])
        self.native.assert_called_once_with(
            "3510", ("ALL",), jobs=32, ccache="/opt/ccache"
        )
        self.torch.assert_called_once_with(
            self.native_result,
            "3510",
            jobs=32,
            ccache="/opt/ccache",
            dependencies=[],
            cann_version="9.2.0",
            python_dependencies=self.python_deps,
        )

        with patch.object(
            entry,
            "resolve_ccache",
            side_effect=ValueError("ccache executable not found: missing"),
        ), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                entry.arguments(BASE + ["--ccache", "missing"])

    def test_serial_build_assembles_in_order(self):
        calls = []
        self.deps.side_effect = lambda plan, **kw: calls.append("third-party") or [
            {"config": item} for item in plan
        ]
        self.native.side_effect = (
            lambda *a, **kw: calls.append("native") or self.native_result
        )
        self.torch.side_effect = lambda *a, **kw: calls.append("torch")
        self.wheel.side_effect = (
            lambda *a: calls.append("wheel") or self.wheel.return_value
        )
        entry.main(BASE)
        self.assertEqual(calls, ["third-party", "native", "torch", "wheel"])
        self.deps.assert_called_once_with(self.plan, bin_deps=())
        self.native.assert_called_once_with("3510", ("ALL",), jobs=32, ccache=None)
        self.assertEqual(
            (self.root / "output/sgl_kernel_npu-test.whl").read_bytes(),
            b"complete wheel",
        )

    def test_parallel_workers_overlap_native_and_preserve_assembly_order(self):
        names = [unit["name"] for unit in self.plan]
        first_wave = threading.Barrier(3)
        third_started = threading.Event()
        count_lock = threading.Lock()
        completed = []
        active = peak = 0

        def dependency(plan, **kwargs):
            nonlocal active, peak
            (item,) = plan
            index = names.index(item["name"])
            self.assertEqual(item, self.plan[index])
            with count_lock:
                active += 1
                peak = max(peak, active)
            if index < 2:
                first_wave.wait(timeout=5)
            if index == 0:
                self.assertTrue(third_started.wait(timeout=5))
            if index == 2:
                third_started.set()
            with count_lock:
                active -= 1
                completed.append(index)
            return [{"config": item}]

        def native(*args, **kwargs):
            first_wave.wait(timeout=5)
            return self.native_result

        self.deps.side_effect = dependency
        self.native.side_effect = native
        entry.main(BASE + PARALLEL)
        self.assertLess(completed.index(1), completed.index(0))
        self.assertEqual(peak, 2)
        self.native.assert_called_once_with("3510", ("ALL",), jobs=32, ccache=None)
        self.torch.assert_called_once_with(
            self.native_result,
            "3510",
            jobs=32,
            ccache=None,
            dependencies=[{"config": item} for item in self.plan],
            cann_version="9.2.0",
            python_dependencies=self.python_deps,
        )
        self.wheel.assert_called_once()

    def test_overlap_only_runs_one_dependency_at_a_time(self):
        barrier = threading.Barrier(2)
        entered = []

        def dependency(plan, **kwargs):
            (item,) = plan
            entered.append(item)
            if len(entered) == 1:
                barrier.wait(timeout=5)
                self.assertEqual(len(entered), 1)
            return [{"config": item}]

        def native(*args, **kwargs):
            barrier.wait(timeout=5)
            return self.native_result

        self.deps.side_effect = dependency
        self.native.side_effect = native
        entry.main(BASE + ["--overlap-native"])
        self.assertEqual(entered, self.plan)
        self.torch.assert_called_once_with(
            self.native_result,
            "3510",
            jobs=32,
            ccache=None,
            dependencies=[{"config": item} for item in self.plan],
            cann_version="9.2.0",
            python_dependencies=self.python_deps,
        )

    def test_units_only_wait_for_all_before_native(self):
        self.deps.side_effect = lambda plan, **kw: [{"config": item} for item in plan]

        def native(*args, **kwargs):
            self.assertEqual(self.deps.call_count, len(self.plan))
            return self.native_result

        self.native.side_effect = native
        entry.main(BASE + ["--third-party-workers", "2"])
        self.torch.assert_called_once_with(
            self.native_result,
            "3510",
            jobs=32,
            ccache=None,
            dependencies=[{"config": item} for item in self.plan],
            cann_version="9.2.0",
            python_dependencies=self.python_deps,
        )

    def test_failed_unit_or_native_cannot_start_assembly(self):
        for fault in ("unit", "native"):
            with self.subTest(fault=fault):
                output = self.root / "output"
                output.mkdir(exist_ok=True)
                (output / "sgl_kernel_npu-stale.whl").write_bytes(b"old wheel")
                self.deps.reset_mock()
                self.native.reset_mock()
                self.deps.side_effect = (
                    RuntimeError("unit failed")
                    if fault == "unit"
                    else lambda plan, **kw: [{"config": item} for item in plan]
                )
                self.native.side_effect = (
                    RuntimeError("native failed") if fault == "native" else None
                )
                with self.assertRaisesRegex(RuntimeError, fault + " failed"):
                    entry.main(BASE + ["--overlap-native"])
                if fault == "unit":
                    self.deps.assert_called_once_with([self.plan[0]], bin_deps=())
                self.torch.assert_not_called()
                self.wheel.assert_not_called()
                self.assertFalse(list((self.root / "output").glob("*.whl")))

    def test_run_disabled_third_party_and_empty_plan(self):
        entry.main(BASE + PARALLEL + ["--artifact", "run"])
        self.assertEqual(
            (self.root / "output/sgl_kernel_npu-3510-all.run").read_bytes(), b"RUN"
        )
        self.torch.assert_not_called()
        entry.main(BASE + PARALLEL + ["--without-third-party"])
        self.deps.assert_not_called()
        self.torch.assert_called_once_with(
            self.native_result,
            "3510",
            jobs=32,
            ccache=None,
            dependencies=[],
            cann_version="9.2.0",
            python_dependencies=self.python_deps,
        )
        self.torch.reset_mock()
        with patch.object(
            third_party, "detect_cann_version", side_effect=RuntimeError("no sdk")
        ):
            entry.main(BASE + PARALLEL + ["--without-third-party"])
        self.torch.assert_called_once_with(
            self.native_result,
            "3510",
            jobs=32,
            ccache=None,
            dependencies=[],
            cann_version=None,
            python_dependencies={},
        )
        with patch.object(third_party, "resolve_plan", return_value=[]):
            entry.main(BASE + PARALLEL)
        self.deps.assert_not_called()

    def test_plan_preserves_all_upstream_arguments_across_targets(self):
        def plan(args):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                entry.main(args)
            return json.loads(out.getvalue())

        for sdk, arch, jobs in product(
            ("9.1.0", "9.2.0", "9.3.0"), ("2201", "3510"), ("16", "32")
        ):
            with self.subTest(sdk=sdk, arch=arch, jobs=jobs):
                args = [
                    "--plan",
                    "--cann-version",
                    sdk,
                    "--arch-version",
                    arch,
                    "--jobs",
                    jobs,
                ]
                serial = plan(args)
                self.assertEqual(serial, plan(args + PARALLEL))
                for unit in serial:
                    commands = unit["commands"]
                    if unit["builder"] == "ops_transformer":
                        self.assertIn("-j" + jobs, commands[0])
                    elif unit["builder"] == "cann_recipes_infer":
                        self.assertEqual(commands[1][-2:], ["--parallel", jobs])
        self.native.assert_not_called()
        self.deps.assert_not_called()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                entry.arguments(BASE + ["--third-party-workers", "0"])


if __name__ == "__main__":
    unittest.main()
