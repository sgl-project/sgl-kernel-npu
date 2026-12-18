"""Shared runtime helpers for Ascend 910B (arch22) tilelang-mlir-ascend (target="npuir") kernels.

Compilation runs in an isolated child subprocess so the parent PyTorch/SGLang worker
process never loads tilelang-mlir-ascend's bundled libtvm.so (avoiding TVM PackedFunc
registry collisions with CANN 8.5's TBE libtvm.so when ops like npu_format_cast run).
At runtime, only the compiled standalone C++ extensions (npu_utils.so and main.so) are
loaded in the worker process, with zero TVM dependency and zero per-call load_binary.
"""

from __future__ import annotations

import ctypes
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
from typing import Any

import torch

_RTLD_LOADED = False
_NPU_UTILS_MOD = None

DTYPE_TO_TL = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float16: "float16",
    torch.int32: "int32",
    torch.int64: "int64",
}


def ensure_torch_rtld_global() -> None:
    """Expose libtorch/libc10 symbols globally so TILELANG_ENABLE_TASKQUEUE=0 launchers load cleanly."""
    global _RTLD_LOADED
    if _RTLD_LOADED:
        return
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    for lib_name in ("libc10.so", "libtorch_cpu.so", "libtorch_python.so"):
        lib_path = os.path.join(torch_lib, lib_name)
        if os.path.isfile(lib_path):
            ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
    _RTLD_LOADED = True


def _load_npu_utils_mod(so_utils_path: str) -> Any:
    global _NPU_UTILS_MOD
    if _NPU_UTILS_MOD is None:
        ensure_torch_rtld_global()
        spec = importlib.util.spec_from_file_location("npu_utils", so_utils_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NPU_UTILS_MOD = mod
    return _NPU_UTILS_MOD


def get_arch22_aiv_count() -> int:
    """Return physical AIV core count for Ascend 910B (40 on 910B3)."""
    if _NPU_UTILS_MOD is not None:
        try:
            n = int(_NPU_UTILS_MOD.get_aicore_num()) * 2
            if n > 0:
                return n
        except Exception:
            pass
    return 40


class CachedNpuirKernel:
    """Zero-TVM, zero-overhead wrapper around a compiled tilelang-mlir-ascend kernel."""

    def __init__(self, meta_dict: dict[str, Any], grid_x: int, device_idx: int) -> None:
        ensure_torch_rtld_global()
        npu_utils_mod = _load_npu_utils_mod(meta_dict["so_utils_path"])

        mod_name = "__tilelang_launcher"
        spec = importlib.util.spec_from_file_location(
            mod_name, meta_dict["so_launcher_path"]
        )
        launcher_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher_mod)

        with open(meta_dict["kernel_bin_path"], "rb") as f:
            kernel_bytes = f.read()

        devbin_handle, t_func, _, _ = npu_utils_mod.load_kernel_binary(
            meta_dict["utils_name"],
            kernel_bytes,
            int(meta_dict["utils_shared"]),
            int(device_idx),
            meta_dict["mix_mode"],
        )

        self._launcher_mod = launcher_mod
        self._kernel_bytes = kernel_bytes
        self._devbin_handle = devbin_handle
        self._grid_x = int(grid_x)
        self._t_func = t_func
        self._launch_npu = launcher_mod.launch
        self._pmeta = meta_dict["launch_packedMetadata"]
        self._meta = meta_dict.get("launch_metadata")
        self._ehook = None
        self._xhook = None
        self._sym_positions = [tuple(x) for x in meta_dict.get("sym_positions", [])]

    def launch(self, *args: Any) -> None:
        import torch_npu

        raw_stream = torch_npu._C._npu_getCurrentRawStream(torch.npu.current_device())
        self._launch_npu(
            self._grid_x,
            1,
            1,
            raw_stream,
            self._t_func,
            self._pmeta,
            self._meta,
            self._ehook,
            self._xhook,
            *args,
            *(int(args[ti].shape[di]) for ti, di in self._sym_positions),
        )


def compile_npuir_kernel_isolated(
    module_name: str,
    builder_name: str,
    builder_kwargs: dict[str, Any],
    grid_x: int,
    device_idx: int,
) -> CachedNpuirKernel:
    """Compile a tilelang-mlir-ascend kernel in a clean subprocess and load only its .so/.bin."""
    worker_code = """
import importlib, json, os, sys
os.environ["TILELANG_ENABLE_TASKQUEUE"] = "0"
from sgl_kernel_npu.implementation.tilelang.attention.gdn._npuir_common import ensure_torch_rtld_global
ensure_torch_rtld_global()
payload = json.loads(sys.argv[1])
mod = importlib.import_module(payload["module"])
builder = getattr(mod, payload["builder"])
k = builder(**payload["kwargs"])
so_launcher = k.so_launcher_path
so_utils = k.so_utils_path
if not so_utils or not os.path.isfile(so_utils):
    from tilelang.utils.npu_utils import NPUUtils
    so_utils = NPUUtils.get().npu_utils_mod.__file__
import hashlib
bin_dir = os.path.join(os.path.expanduser("~"), ".tilelang", "npuir_bins")
os.makedirs(bin_dir, exist_ok=True)
bin_sha = hashlib.sha256(k.utils_kernel_src).hexdigest()
bin_path = os.path.join(bin_dir, f"{bin_sha}.bin")
if not os.path.exists(bin_path):
    tmp_bin = bin_path + f".tmp.{os.getpid()}"
    with open(tmp_bin, "wb") as f:
        f.write(k.utils_kernel_src)
    os.replace(tmp_bin, bin_path)
out = {
    "so_launcher_path": so_launcher,
    "so_utils_path": so_utils,
    "kernel_bin_path": bin_path,
    "utils_name": k.utils_name,
    "utils_shared": int(k.utils_shared),
    "mix_mode": k.mix_mode,
    "launch_packedMetadata": k.launch_packedMetadata,
    "sym_positions": [[int(pos[0]), int(pos[1])] for pos in k.symbolic.values()],
    "launch_metadata": k.launch_metadata if isinstance(k.launch_metadata, (dict, list, str, int, float, bool, type(None))) else None,
}
print("__NPUIR_META__" + json.dumps(out))
"""
    payload = json.dumps(
        {"module": module_name, "builder": builder_name, "kwargs": builder_kwargs}
    )
    env = os.environ.copy()
    env["TILELANG_ENABLE_TASKQUEUE"] = "0"
    # Ensure child subprocess does not waste memory on NPU init
    env.setdefault("OMP_NUM_THREADS", "4")

    lock_path = os.path.join(os.path.expanduser("~"), ".tilelang_npuir_compile.lock")
    with open(lock_path, "w") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", worker_code, payload],
                capture_output=True,
                text=True,
                env=env,
            )
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated tilelang-mlir-ascend compile failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    meta_dict = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__NPUIR_META__"):
            meta_dict = json.loads(line[len("__NPUIR_META__") :])
            break
    if meta_dict is None:
        raise RuntimeError(
            f"Missing __NPUIR_META__ from compile subprocess:\n{proc.stdout[-2000:]}"
        )

    return CachedNpuirKernel(meta_dict, grid_x, device_idx)
