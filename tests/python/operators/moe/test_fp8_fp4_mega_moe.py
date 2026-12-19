"""The registry is always available. Only the EP8 test needs DeepGEMM-Ascend."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

# DeepSeek-V4.1 Flash EP8 decode, local token rows per rank.
perf_shape = [288, 224, 512, 2048]


def test_fp8_fp4_mega_moe_registration():
    from sgl_kernel_npu.operators import list_impls
    from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe, mega_moe

    assert list_impls(fp8_fp4_mega_moe) == ["auto", "deep_gemm"]
    assert "deep_gemm" not in list_impls(mega_moe)


@pytest.fixture
def load_kernel():
    from sgl_kernel_npu.operators.moe.fp8_fp4_mega_moe import _load_kernel

    _load_kernel.cache_clear()
    yield _load_kernel
    _load_kernel.cache_clear()


def test_missing_provider(load_kernel, monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    with pytest.raises(ImportError, match="DeepGEMM-Ascend"):
        load_kernel()


@pytest.mark.parametrize(
    "options",
    [{}, {"shared_routed_post_scale": 1.0}, {"num_ai_cores": 20}],
)
def test_forward_only_requested_options(load_kernel, monkeypatch, options):
    from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("the public operator requires arch35")
    kernel = Mock()
    monkeypatch.setitem(
        sys.modules, "deep_gemm", SimpleNamespace(fp8_fp4_mega_moe=kernel)
    )
    inputs = (object(), object(), object(), object())
    shared = dict(shared_l1_weights=object(), shared_l2_weights=object())
    fp8_fp4_mega_moe(*inputs, **shared, **options)
    kernel.assert_called_once_with(
        *inputs,
        **shared,
        low_latency=True,
        activation_clamp=None,
        **options,
    )


@pytest.mark.extra_checks
def test_fp8_fp4_mega_moe_ep8(request):
    import torch
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35 or torch.npu.device_count() < 8:
        pytest.skip("requires eight arch35 NPUs")
    if find_spec("deep_gemm") is None:
        pytest.skip("install DeepGEMM-Ascend to run EP8")
    if hasattr(request.config, "workerinput"):
        raise pytest.UsageError("run the EP8 test serially without xdist")

    # Reuse one HCCL group for all shapes.
    worker = Path(__file__).with_name("fp8_fp4_mega_moe_worker.py")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(worker),
        "--rows",
        "1",
        "257",
        *map(str, perf_shape),
    ]
    if request.config.getoption("enable_perf"):
        command.append("--perf")
    subprocess.run(command, check=True, timeout=1200)
