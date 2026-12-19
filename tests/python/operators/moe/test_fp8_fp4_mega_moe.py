"""The registry is always available. Only the EP8 test needs the optional wheel."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

# DeepSeek-V4.1 Flash EP8 decode, local token rows per rank.
perf_shape = [288, 224, 512, 2048]


def test_fp8_fp4_mega_moe_registration():
    from sgl_kernel_npu.operators import list_impls
    from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe, mega_moe

    assert list_impls(fp8_fp4_mega_moe) == ["auto", "deep_gemm"]
    assert "deep_gemm" not in list_impls(mega_moe)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="single-token"),
        pytest.param(257, id="tile-tail"),
        *(pytest.param(n, id=f"flash-ep8-{n}-rows") for n in perf_shape),
    ],
)
def test_fp8_fp4_mega_moe_ep8(request, rows):
    import torch
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35 or torch.npu.device_count() < 8:
        pytest.skip("requires eight arch35 NPUs")
    if find_spec("deep_gemm") is None:
        pytest.skip("build the provider with bash build.sh -a deepgemm")
    if hasattr(request.config, "workerinput"):
        raise pytest.UsageError("run the EP8 test serially without xdist")

    # Each pytest case owns a complete EP8 group. Keep rank-local state out of pytest.
    worker = Path(__file__).with_name("fp8_fp4_mega_moe_worker.py")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(worker),
        "--rows",
        str(rows),
    ]
    enable_perf = request.config.getoption("enable_perf")
    if enable_perf is None:
        enable_perf = rows in perf_shape
    if not enable_perf:
        command.append("--accuracy-only")
    subprocess.run(command, check=True, timeout=1200)
