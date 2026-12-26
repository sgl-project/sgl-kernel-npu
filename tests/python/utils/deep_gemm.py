import importlib.util

import pytest
import torch


@pytest.fixture
def require_arch35():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("An Ascend NPU is required")
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("DeepGEMM-Ascend requires arch35")


@pytest.fixture
def require_deep_gemm(require_arch35):
    if importlib.util.find_spec("deep_gemm") is None:
        pytest.skip("Optional sgl-deepgemm-ascend wheel is absent")


def operand(shape, kind, *, packed_scales=False):
    """Generate reproducible MX inputs on CPU, including both FP4 nibbles."""
    with torch.device("cpu"):
        if kind == "bf16":
            return torch.randn(shape, dtype=torch.bfloat16).npu()
        if kind == "fp4":
            data = torch.randint(
                -128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8
            )
        else:
            data = torch.randn(shape).to(torch.float8_e4m3fn)
        exponents = torch.randint(-2, 1, (*shape[:-1], shape[-1] // 32))
        if packed_scales:
            scales = (exponents + 127).byte().view(torch.int16)
        else:
            scales = torch.exp2(exponents.float())
    return data.npu(), scales.npu()
