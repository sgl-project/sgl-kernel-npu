"""Public-interface tests for norm.fused_gdn_rmsnorm_gated_quant."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Borrowed Qwen3.5 / Qwen3-Next Gated DeltaNet v-head dimensions (D=128) for perf monitoring.
perf_shape = [
    (16, 32, 128),
    (512, 48, 128),
]

QUANT_STANDARD = {
    "torch.int8": AccuracyStandard(atol=1, rtol=0),
    "torch.float32": AccuracyStandard(atol=1e-6, rtol=5e-3),
}


def generate_data(shape, x_dtype, weight_dtype, layout, mode):
    """Build NPU inputs under conftest's default NPU device context."""
    rows, num_heads, head_dim = shape
    torch.manual_seed(42)

    if layout == "strided_qkvz" and rows > 0:
        # Simulate slicing x or z out of a wider 16-element-aligned QKVZ projection row.
        width = num_heads * head_dim
        extra_cols = 512
        packed_x = torch.randn((rows, width + extra_cols), dtype=x_dtype)
        packed_z = torch.randn((rows, width + extra_cols), dtype=torch.bfloat16)
        x = packed_x[:, :width].view(rows, num_heads, head_dim)
        z = packed_z[:, extra_cols : extra_cols + width].view(rows, num_heads, head_dim)
    else:
        x = torch.randn(shape, dtype=x_dtype)
        z = torch.randn(shape, dtype=x_dtype)

    weight = torch.randn((head_dim,), dtype=weight_dtype) + 1.0
    if mode == "zero":
        x.zero_()
    elif mode != "normal":
        raise ValueError(f"Unknown mode: {mode}")
    return x, z, weight


@pytest.mark.parametrize(
    "shape",
    [
        # Borrowed Qwen3.5-35B-A3B GDN v-head dimensions (TP=1 decode & TP=4 verify).
        pytest.param((1, 32, 128), id="gdn-32h-decode-t1"),
        pytest.param((16, 32, 128), id="gdn-32h-decode-t16"),
        pytest.param((12, 8, 128), id="gdn-8h-tp4-verify"),
        # Borrowed 48-head GDN maximum supported width (48 * 128 = 6144) prefill.
        pytest.param((512, 48, 128), id="gdn-48h-maxwidth-prefill"),
        # Edge case: minimum supported head count (2 heads) and odd prime token count.
        pytest.param((37, 2, 128), id="edge-min-2heads-odd-rows"),
        # Supplementary empty-batch edge case.
        pytest.param(
            (0, 16, 128), id="edge-empty-rows", marks=pytest.mark.extra_checks
        ),
    ],
)
@pytest.mark.parametrize(
    "x_dtype,weight_dtype",
    [
        pytest.param(torch.bfloat16, torch.float32, id="bf16-wfp32"),
        pytest.param(torch.float16, torch.bfloat16, id="fp16-wbf16"),
        pytest.param(
            torch.bfloat16,
            torch.float16,
            id="bf16-wfp16",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
def test_fused_gdn_rmsnorm_gated_quant(shape, x_dtype, weight_dtype, activation):
    from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

    x, z, weight = generate_data(
        shape, x_dtype, weight_dtype, layout="contiguous", mode="normal"
    )
    executor = check_accuracy(
        fused_gdn_rmsnorm_gated_quant,
        args=(x, z, weight),
        kwargs={"eps": 1e-6, "activation": activation, "in_scale": 1.0},
        standard=QUANT_STANDARD,
    )
    check_performance(
        executor,
        enable_perf=(
            shape in perf_shape
            and x_dtype == torch.bfloat16
            and weight_dtype == torch.float32
            and activation == "swish"
        ),
    )


@pytest.mark.parametrize(
    "layout,mode,in_scale,activation",
    [
        pytest.param("strided_qkvz", "normal", 0.5, "silu", id="strided-scaled-silu"),
        pytest.param("strided_qkvz", "normal", 1.0, "sigmoid", id="strided-sigmoid"),
        pytest.param("contiguous", "zero", 1.0, "swish", id="zero-input-scale-floor"),
    ],
)
def test_fused_gdn_rmsnorm_gated_quant_layouts_and_modes(
    layout, mode, in_scale, activation
):
    from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

    x, z, weight = generate_data(
        (29, 16, 128), torch.bfloat16, torch.float32, layout=layout, mode=mode
    )
    executor = check_accuracy(
        fused_gdn_rmsnorm_gated_quant,
        args=(x, z, weight),
        kwargs={"eps": 1e-6, "activation": activation, "in_scale": in_scale},
        standard=QUANT_STANDARD,
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
def test_fused_gdn_rmsnorm_gated_quant_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

    x = torch.randn((4, 8, 128), dtype=torch.bfloat16)
    z = torch.randn((4, 8, 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.float32)

    with pytest.raises(ValueError, match="activation"):
        fused_gdn_rmsnorm_gated_quant(x, z, w, activation="gelu")

    with pytest.raises(ValueError, match="num_heads"):
        odd_x = torch.randn((4, 3, 128), dtype=torch.bfloat16)
        fused_gdn_rmsnorm_gated_quant(odd_x, odd_x, w)

    with pytest.raises(ValueError, match="head_dim"):
        bad_d = torch.randn((4, 8, 64), dtype=torch.bfloat16)
        fused_gdn_rmsnorm_gated_quant(
            bad_d, bad_d, torch.ones((64,), dtype=torch.float32)
        )
