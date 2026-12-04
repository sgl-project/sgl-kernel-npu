"""Public-interface tests for activation.fused_attn_gate_dynamic_quant."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Representative full-attention output projection widths (borrowed model dimensions).
perf_shape = [
    (16, 16, 256),
    (512, 32, 128),
]

QUANT_STANDARD = {
    "torch.int8": AccuracyStandard(atol=1, rtol=0),
    "torch.float32": AccuracyStandard(atol=1e-6, rtol=5e-3),
}


def generate_data(shape, dtype, gate_layout, mode):
    """Build contiguous attn_out and contiguous or strided gate tensors."""
    torch.manual_seed(42)
    if len(shape) == 2:
        rows, width = shape
        attn_out = torch.randn((rows, width), dtype=dtype)
        if gate_layout == "strided" and rows > 0:
            padded = torch.randn((rows, width + 256), dtype=dtype)
            gate = padded[:, 128 : 128 + width]
        else:
            gate = torch.randn((rows, width), dtype=dtype)
    else:
        rows, num_heads, head_dim = shape
        attn_out = torch.randn((rows, num_heads, head_dim), dtype=dtype)
        if gate_layout == "strided" and rows > 0:
            # Simulate interleaved [rows, num_heads * 2 * head_dim + kv_dim] Q-gate+KV slice
            # where gate is [:, :num_heads * 2 * head_dim].view(rows, num_heads, 2 * head_dim)[..., head_dim:].
            kv_dim = 512
            qgate_kv = torch.randn(
                (rows, num_heads * 2 * head_dim + kv_dim), dtype=dtype
            )
            gate = qgate_kv[:, : num_heads * 2 * head_dim].view(
                rows, num_heads, 2 * head_dim
            )[..., head_dim:]
        else:
            gate = torch.randn((rows, num_heads, head_dim), dtype=dtype)

    if mode == "zero":
        attn_out.zero_()
    elif mode != "normal":
        raise ValueError(f"Unknown mode: {mode}")
    return attn_out, gate


@pytest.mark.parametrize(
    "shape,gate_layout",
    [
        # Borrowed gated full-attention 3D strided Q-gate layouts (zero-copy 3D gate).
        pytest.param((1, 16, 256), "strided", id="attn-16x256-strided-decode-t1"),
        pytest.param((16, 16, 256), "strided", id="attn-16x256-strided-decode-t16"),
        pytest.param((512, 32, 128), "strided", id="attn-32x128-strided-prefill"),
        # Contiguous 2D gate layout and maximum supported width (8192).
        pytest.param((24, 6144), "contiguous", id="attn-2d-6144-contiguous"),
        pytest.param((19, 32, 256), "strided", id="attn-maxwidth-8192-odd-rows"),
        # Edge case: minimum supported width (32 = 2 * 16) and odd row count.
        pytest.param((53, 2, 16), "strided", id="edge-minwidth-32-multiwave"),
        pytest.param(
            (0, 16, 128),
            "contiguous",
            id="edge-empty-rows",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float16, id="fp16"),
    ],
)
def test_fused_attn_gate_dynamic_quant(shape, gate_layout, dtype):
    from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

    attn_out, gate = generate_data(shape, dtype, gate_layout=gate_layout, mode="normal")
    executor = check_accuracy(
        fused_attn_gate_dynamic_quant,
        args=(attn_out, gate),
        standard=QUANT_STANDARD,
    )
    check_performance(
        executor,
        enable_perf=(
            shape in perf_shape and gate_layout == "strided" and dtype == torch.bfloat16
        ),
    )


def test_fused_attn_gate_dynamic_quant_zero_rows_and_2d_strided():
    from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

    attn_out, gate = generate_data(
        (17, 2048), torch.bfloat16, gate_layout="strided", mode="zero"
    )
    executor = check_accuracy(
        fused_attn_gate_dynamic_quant,
        args=(attn_out, gate),
        standard=QUANT_STANDARD,
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
def test_fused_attn_gate_dynamic_quant_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

    attn_out = torch.randn((4, 16, 128), dtype=torch.bfloat16)
    bad_width = torch.randn((4, 48), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="multiple of 32"):
        fused_attn_gate_dynamic_quant(bad_width, bad_width)

    noncontig_attn = torch.randn((4, 256, 16), dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        fused_attn_gate_dynamic_quant(noncontig_attn, attn_out)
