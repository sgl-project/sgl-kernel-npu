"""Public-interface tests for activation.fused_swiglu_dynamic_quant."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Representative shared-expert and dense MLP [rows, 2 * intermediate_size] shapes.
perf_shape = [
    (16, 2048),
    (256, 28672),
]

QUANT_STANDARD = {
    "torch.int8": AccuracyStandard(atol=1, rtol=0),
    "torch.float32": AccuracyStandard(atol=1e-6, rtol=5e-3),
}


def generate_data(shape, dtype, mode):
    """Build contiguous gate-up MLP tensor [..., 2 * C]."""
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=dtype)
    if mode == "zero":
        x.zero_()
    elif mode != "normal":
        raise ValueError(f"Unknown mode: {mode}")
    return (x,)


@pytest.mark.parametrize(
    "shape",
    [
        # Borrowed Qwen3.5 / DeepSeek-V3 shared-expert & TP-sharded MLP widths (C=640, 1024).
        pytest.param((1, 1280), id="shared-expert-c640-decode-t1"),
        pytest.param((16, 2048), id="shared-expert-c1024-decode-t16"),
        # Borrowed dense MLP intermediate widths exercising 3584, 1024, and 2048 UB tiles.
        pytest.param((256, 28672), id="dense-mlp-c14336-tile3584-prefill"),
        pytest.param((32, 34816), id="dense-mlp-c17408-tile1024"),
        pytest.param((13, 36864), id="maxwidth-c18432-tile2048-odd-rows"),
        # Edge cases: minimum width C=128 across multiple AIV waves and 3D leading shape.
        pytest.param((55, 256), id="edge-minwidth-c128-multiwave"),
        pytest.param((3, 5, 1024), id="edge-3d-batch-seq"),
        pytest.param((0, 1024), id="edge-empty-rows", marks=pytest.mark.extra_checks),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float16, id="fp16"),
    ],
)
def test_fused_swiglu_dynamic_quant(shape, dtype):
    from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

    (x,) = generate_data(shape, dtype, mode="normal")
    executor = check_accuracy(
        fused_swiglu_dynamic_quant,
        args=(x,),
        standard=QUANT_STANDARD,
    )
    check_performance(
        executor,
        enable_perf=(shape in perf_shape and dtype == torch.bfloat16),
    )


def test_fused_swiglu_dynamic_quant_zero_input():
    from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

    (x,) = generate_data((9, 2048), torch.bfloat16, mode="zero")
    executor = check_accuracy(
        fused_swiglu_dynamic_quant,
        args=(x,),
        standard=QUANT_STANDARD,
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
def test_fused_swiglu_dynamic_quant_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

    with pytest.raises(ValueError, match="multiple of 128"):
        fused_swiglu_dynamic_quant(torch.randn((4, 384), dtype=torch.bfloat16))

    with pytest.raises(ValueError, match="contiguous"):
        noncontig = torch.randn((4, 2048), dtype=torch.bfloat16)[:, :1024]
        fused_swiglu_dynamic_quant(noncontig)
