#!/usr/bin/env python3
"""Build sgl-kernel-npu from selected AICORE, AICPU and HOST operators and Python sources."""
import argparse
import os
import re
import shutil
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python/sgl_kernel_npu"))

from build_tools.cann import (
    PROJECT_ROOT,
    _remove_tree,
    build_cann,
    parse_operators,
    resolve_ccache,
)


def arguments(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--arch-version",
        choices=("2201", "3510"),
        help="required architecture coverage, except for standalone --make-clean",
    )
    parser.add_argument(
        "--ops",
        default="all",
        help="all supported AICORE/AICPU/HOST operators, or comma-separated operator IDs",
    )
    parser.add_argument(
        "--artifact",
        choices=("run", "wheel"),
        default="wheel",
        help="AICORE/AICPU/HOST RUN installer or complete sgl-kernel-npu wheel",
    )
    parser.add_argument(
        "-j", "--jobs", type=int, default=16, help="parallel compilation jobs"
    )
    parser.add_argument(
        "--ccache",
        nargs="?",
        const="ccache",
        metavar="PROGRAM",
        help="cache CMake C/C++ compilations with ccache; infer PROGRAM from PATH "
        "unless one is given",
    )
    third_party = parser.add_mutually_exclusive_group()
    third_party.add_argument(
        "--third-party",
        help="comma-separated third-party profile filenames without .json; default: all",
    )
    third_party.add_argument(
        "--without-third-party",
        action="store_true",
        help="build only repository-owned operators",
    )
    parser.add_argument(
        "--third-party-workers",
        type=int,
        default=1,
        help="maximum number of third-party units to build at once for a wheel; each keeps its --jobs setting",
    )
    parser.add_argument(
        "--overlap-native",
        action="store_true",
        help="build the repository RUN alongside the selected third-party wheel dependencies",
    )
    parser.add_argument(
        "--bin_deps",
        "--bin-deps",
        dest="bin_deps",
        metavar="SPEC",
        help="prefer published third-party binaries: 'all' or comma-separated "
        "module names; unlisted modules build from source",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print third-party build commands without building",
    )
    parser.add_argument(
        "--cann-version",
        help="CANN profile version for --plan only; builds detect the SDK version",
    )
    parser.add_argument(
        "--make-clean",
        action="store_true",
        help="remove this build's intermediates; used alone, clean and exit",
    )
    args = parser.parse_args(argv)
    if args.ccache is not None:
        try:
            args.ccache = resolve_ccache(args.ccache)
        except ValueError as error:
            parser.error(str(error))
    if args.cann_version and not args.plan:
        parser.error("--cann-version is only available with --plan")
    if not args.arch_version and argv != ["--make-clean"]:
        parser.error("--arch-version is required")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.third_party_workers < 1:
        parser.error("--third-party-workers must be positive")
    if args.third_party is not None:
        if args.artifact != "wheel":
            parser.error("--third-party requires --artifact wheel")
        args.third_party = tuple(name.strip() for name in args.third_party.split(","))
        if any(
            not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in args.third_party
        ) or len(set(args.third_party)) != len(args.third_party):
            parser.error("--third-party requires distinct, nonempty profile names")
    if args.bin_deps is not None:
        if args.without_third_party:
            parser.error("--bin_deps requires third-party dependencies to be built")
        if args.artifact != "wheel":
            parser.error("--bin_deps requires --artifact wheel")
        args.bin_deps = tuple(name.strip() for name in args.bin_deps.split(","))
        if any(
            not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in args.bin_deps
        ) or len(set(args.bin_deps)) != len(args.bin_deps):
            parser.error("--bin_deps requires distinct, nonempty module names")
        if "all" in args.bin_deps and args.bin_deps != ("all",):
            parser.error("--bin_deps 'all' cannot be combined with module names")
    try:
        args.native_operators = parse_operators(args.ops)
    except ValueError as error:
        parser.error(str(error))
    return args


def concurrent_components(plan, workers, build_dependencies, native=None):
    """Keep a bounded number of complete unit builds active and preserve plan order."""
    units = iter(enumerate(plan))
    results = [None] * len(plan)
    native_build = None
    workers = min(workers, len(plan))
    with ThreadPoolExecutor(max_workers=workers + int(native is not None)) as pool:
        pending = {pool.submit(native): None} if native is not None else {}
        free_slots = workers
        while True:
            for index, unit in islice(units, free_slots):
                pending[pool.submit(build_dependencies, [unit])] = index
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            free_slots = 0
            for future in done:
                index = pending.pop(future)
                if index is None:
                    native_build = future.result()
                else:
                    (results[index],) = future.result()
                    free_slots += 1
    return results, native_build


def main(argv=None):
    args = arguments(argv)
    if (PROJECT_ROOT / "build").is_symlink():
        raise RuntimeError("Refusing a symlinked build root")
    if args.make_clean:
        for name in ("cann", "torch", "wheel"):
            _remove_tree(PROJECT_ROOT / "build" / name)
        if not args.arch_version:
            print("sgl-kernel-npu intermediates removed")
            return

    from build_tools.third_party import (
        build_dependencies,
        detect_cann_version,
        resolve_plan,
        resolve_python_dependencies,
    )

    plan = []
    cann_version = None
    if not args.without_third_party and args.artifact == "wheel":
        cann_version = args.cann_version or detect_cann_version()
        plan = resolve_plan(
            cann_version,
            args.arch_version,
            args.jobs,
            third_party=args.third_party,
        )
    if args.plan:
        import json

        print(json.dumps(plan, indent=2))
        return
    python_dependencies = {}
    if args.artifact == "wheel":
        if cann_version is None:
            try:
                cann_version = detect_cann_version()
            except RuntimeError:
                cann_version = None
        if cann_version is not None:
            # Validate python_deps.json before starting long native/third-party builds.
            python_dependencies = resolve_python_dependencies(
                cann_version, args.arch_version
            )
    native = partial(
        build_cann,
        args.arch_version,
        args.native_operators,
        jobs=args.jobs,
        ccache=args.ccache,
    )
    native_build = None
    output = PROJECT_ROOT / "output"
    extension = "whl" if args.artifact == "wheel" else "run"

    def prepare_output():
        output.mkdir(exist_ok=True)
        for path in output.glob(f"sgl_kernel_npu-*.{extension}"):
            path.unlink()

    bin_deps = ()
    if args.bin_deps:
        if not plan:
            raise ValueError("--bin_deps requires third-party dependencies to be built")
        if args.bin_deps == ("all",):
            bin_deps = True
        else:
            available = {item["name"] for item in plan}
            unknown = [name for name in args.bin_deps if name not in available]
            if unknown:
                raise ValueError(
                    "--bin_deps names not in this build plan: "
                    + ", ".join(unknown)
                    + "; available: "
                    + ", ".join(sorted(available))
                )
            bin_deps = frozenset(args.bin_deps)

    dependencies = []
    if plan and (args.third_party_workers > 1 or args.overlap_native):
        # A native build may now fail before all dependencies have finished.
        prepare_output()
        dependencies, native_build = concurrent_components(
            plan,
            args.third_party_workers,
            partial(build_dependencies, bin_deps=bin_deps),
            native if args.overlap_native else None,
        )
    else:
        dependencies = build_dependencies(plan, bin_deps=bin_deps) if plan else []
        prepare_output()

    if native_build is None:
        native_build = native()
    if args.artifact == "run":
        destination = (
            output
            / f"sgl_kernel_npu-{args.arch_version}-{native_build.selection_kind}.run"
        )
        shutil.copy2(native_build.package, destination)
    else:
        from build_tools.torch_wheel import build_torch, build_wheel

        package = build_torch(
            native_build,
            args.arch_version,
            jobs=args.jobs,
            ccache=args.ccache,
            dependencies=dependencies,
            cann_version=cann_version,
            python_dependencies=python_dependencies,
        )
        wheel = build_wheel(package)
        destination = output / wheel.name
        shutil.copy2(wheel, destination)
    print(f"ARTIFACT: {destination}")


if __name__ == "__main__":
    if os.environ.get("SGL_REFACTOR_STAGED_PACKAGE"):
        from build_tools.torch_wheel import setup_refactor

        setup_refactor()
    else:
        try:
            main()
        except (OSError, RuntimeError, ValueError) as error:
            print(f"FAIL: {error}", file=sys.stderr)
            sys.exit(1)
