"""Gate automatic promotion on an installed wheel, without executing device kernels."""

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPAPI = "op_api/lib/libcust_opapi.so"


def verify_install(args, package):
    # The build helpers add the source tree to sys.path. Remove it before
    # importing the installed package, even when running from the checkout.
    original = sys.path[:]
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        import third_party_ci_cache as cache
        from build_tools.torch_wheel import verify_wheel

        locked, _ = cache.locked_entries(args.artifact_lock, args.dependency_lock_id)
        verify_wheel(args.wheel, package)
        manifest = json.loads((package / "_build_manifest.json").read_text())
        units = manifest["third_party"]
        names = [unit["name"] for unit in units]
        if (
            manifest["arch_version"] != args.arch_version
            or manifest["selection_kind"] != "all"
            or not manifest["operators_by_type"]["cann"]
            or not names
            or len(set(names)) != len(names)
            or names != [entry["name"] for entry in locked.values()]
        ):
            raise ValueError("Expected a full wheel with all candidate units")

        for unit, entry in zip(units, locked.values()):
            config = dict(unit)
            for key in ("files", "vendor_directory", "binding", "opapi_soname"):
                del config[key]
            _, details = cache.tp.build_fingerprint(config)
            inputs = cache.portable_inputs(details, config["builder"])
            recipe = cache.digest(
                dict(config=inputs["config"], scripts=inputs["scripts"])
            )
            if (
                entry["machine"] != platform.machine()
                or entry["arch_version"] != args.arch_version
                or entry["cann_version"] != args.cann_version
                or recipe != entry["recipe_sha256"]
            ):
                raise ValueError(
                    "Wheel differs from candidate recipe for " + unit["name"]
                )
        return units
    finally:
        sys.path[:] = original


def selected_module_loaded(ops, names, root):
    # stage_python selects flat modules or category/operator packages.
    # Some device kernels have no Python entry point of their own.
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith(ops.__name__ + "."):
            continue
        parts = module_name[len(ops.__name__) + 1 :].split(".")
        if parts[-1] not in names or len(parts) not in (1, 2):
            continue
        path = (
            root / (parts[0] + ".py")
            if len(parts) == 1
            else root.joinpath(*parts, "__init__.py")
        )
        if (
            getattr(module, "__file__", None)
            and Path(module.__file__).resolve() == path
        ):
            return True
    return False


def load_installed(package, units):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.path.insert(0, str(package.parent))
    module = importlib.import_module("sgl_kernel_npu")
    if Path(module.__file__).resolve() != package / "__init__.py":
        raise RuntimeError("Imported sgl_kernel_npu from outside the installed wheel")
    import torch

    native = package / "lib/libsgl_kernel_npu.so"
    if str(native) not in torch.ops.loaded_libraries:
        raise RuntimeError(f"Torch did not load {native}")

    for unit in units:
        name = unit["name"]
        print(f"Checking installed vendor and bindings for {name}", flush=True)
        vendor = package / "_cann/vendors" / unit["vendor_directory"]
        files = {
            p.relative_to(vendor).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in vendor.rglob("*")
            if p.is_file()
        }
        if files != unit["files"] or OPAPI not in files:
            raise RuntimeError(f"Installed vendor differs from the manifest for {name}")
        ctypes.CDLL(str(vendor / OPAPI))
        if unit.get("python_bindings", True):
            binding = importlib.import_module("sgl_kernel_npu._third_party." + name)
            expected = package / "_third_party" / name / "__init__.py"
            if Path(binding.__file__).resolve() != expected:
                raise RuntimeError(f"Unexpected binding origin for {name}")
            # Transformer registers JIT kernels on first use. Only Recipes
            # registers its precompiled Torch operators at import time.
            if unit["builder"] == "cann_recipes_infer":
                namespace = getattr(torch.ops, name)
                for op in unit["ops"]:
                    function = getattr(binding, op, None)
                    if not callable(function) or function is not getattr(
                        namespace, op, None
                    ):
                        raise RuntimeError(f"Missing precompiled binding {name}.{op}")
            else:
                ops = sys.modules.get(binding.__name__ + ".ops")
                if (
                    ops is None
                    or Path(ops.__file__).resolve()
                    != expected.parent / "ops/__init__.py"
                    or not selected_module_loaded(
                        ops, unit["ops"], expected.parent / "ops"
                    )
                ):
                    raise RuntimeError(f"Missing installed operator modules for {name}")


def main():
    if not sys.flags.isolated:
        raise SystemExit("Run the wheel check with python -I")
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("wheel", "site", "artifact-lock"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("arch-version", "cann-version", "dependency-lock-id"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    package = args.site.resolve() / "sgl_kernel_npu"
    units = verify_install(args, package)
    load_installed(package, units)
    print(f"Loaded {args.wheel.name} and {len(units)} third-party units on the host")


if __name__ == "__main__":
    main()
