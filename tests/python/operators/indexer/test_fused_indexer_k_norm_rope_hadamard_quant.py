import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Representative production shapes monitored for performance regressions:
# (bs, is_rms_norm, is_neox_style)
PERF_CASES = {
    (
        16,
        False,
        False,
    ),  # GLM-5 / GLM-5.2 decode batch 16 (LayerNorm + interleaved RoPE).
    (256, True, True),  # Short/chunked prefill 256 tokens (RMSNorm + NeoX RoPE).
}

QUANT_STANDARD = {
    "torch.int8": AccuracyStandard(atol=1, rtol=0),
    "torch.float16": AccuracyStandard(atol=1e-3, rtol=5e-3),
    "torch.float32": AccuracyStandard(atol=1e-5, rtol=5e-3),
    "torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2),
}


def _make_hadamard_128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / (128.0**0.5)).to(torch.bfloat16).contiguous()


def generate_test_data(bs: int, *, zero_row: bool = False):
    torch.manual_seed(2027)
    k_proj = torch.randn(bs, 128, dtype=torch.bfloat16)
    if zero_row and bs > 0:
        k_proj[0].zero_()
    norm_weight = torch.randn(128, dtype=torch.float32) * 0.2 + 1.0
    norm_bias = torch.randn(128, dtype=torch.float32) * 0.05
    max_pos = max(bs * 4, 64)
    angles = torch.randn(max_pos, 32, dtype=torch.float32)
    cos_sin = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).to(
        torch.bfloat16
    )
    positions = (torch.arange(bs, dtype=torch.int64) * 5) % max_pos
    hadamard = _make_hadamard_128()
    return k_proj, norm_weight, norm_bias, positions, cos_sin, hadamard


@pytest.mark.parametrize(
    "bs,is_rms_norm,is_neox_style",
    [
        # Production decode: GLM-5 / GLM-5.2 LayerNorm + interleaved RoPE.
        pytest.param(16, False, False, id="glm5-decode-b16-layernorm-interleave"),
        # Production prefill slice: DeepSeek-V3.2 RMSNorm + NeoX RoPE.
        pytest.param(256, True, True, id="dsv32-prefill-b256-rmsnorm-neox"),
        # Edge case: single-token decode + partial tile mask.
        pytest.param(1, True, False, id="edge-single-token-b1"),
        # Edge case: unaligned tail rows + zero-variance first row.
        pytest.param(19, False, True, id="edge-tail-and-zero-row-b19"),
    ],
)
def test_fused_indexer_k_norm_rope_hadamard_quant(bs, is_rms_norm, is_neox_style):
    from sgl_kernel_npu.operators.indexer import (
        fused_indexer_k_norm_rope_hadamard_quant,
    )

    k_proj, norm_w, norm_b, positions, cos_sin, hadamard = generate_test_data(
        bs, zero_row=(bs == 19)
    )
    prepared_h = not is_neox_style
    if prepared_h:
        hadamard = torch.cat(
            (hadamard[0:64:2], hadamard[1:64:2], hadamard[64:128]), dim=0
        ).contiguous()
    bias = None if is_rms_norm else norm_b
    executor = check_accuracy(
        fused_indexer_k_norm_rope_hadamard_quant,
        args=(k_proj, norm_w, bias, 1e-6, positions, cos_sin, hadamard),
        kwargs={
            "is_rms_norm": is_rms_norm,
            "is_neox_style": is_neox_style,
            "do_quant": True,
            "scale_dtype": torch.float32,
            "hadamard_is_prepared": prepared_h,
        },
        standard=QUANT_STANDARD,
    )
    enable_perf = (bs, is_rms_norm, is_neox_style) in PERF_CASES
    check_performance(executor, enable_perf=enable_perf)


def test_fused_indexer_k_empty_batch():
    """Empty batch returns empty tensors without launching device tasks."""
    from sgl_kernel_npu.operators.indexer import (
        fused_indexer_k_norm_rope_hadamard_quant,
    )

    k_proj, norm_w, _, positions, cos_sin, hadamard = generate_test_data(0)
    check_accuracy(
        fused_indexer_k_norm_rope_hadamard_quant,
        args=(k_proj, norm_w, None, 1e-6, positions, cos_sin, hadamard),
        kwargs={"is_rms_norm": True, "is_neox_style": True, "do_quant": True},
        standard=QUANT_STANDARD,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "three_dim,apply_rope,do_quant,use_hadamard,prepared_h",
    [
        pytest.param(
            False, True, True, True, False, id="interleave-unprepared-hadamard"
        ),
        pytest.param(True, True, True, True, True, id="3d-input-prepermuted-hadamard"),
        pytest.param(False, False, True, True, False, id="skip-rope-quant"),
        pytest.param(False, True, True, False, False, id="rope-quant-no-hadamard"),
        pytest.param(True, True, False, False, False, id="norm-rope-bf16-only"),
    ],
)
def test_fused_indexer_k_extra_modes(
    three_dim, apply_rope, do_quant, use_hadamard, prepared_h
):
    from sgl_kernel_npu.operators.indexer import (
        fused_indexer_k_norm_rope_hadamard_quant,
    )

    k_proj, norm_w, norm_b, positions, cos_sin, hadamard = generate_test_data(9)
    if three_dim:
        k_proj = k_proj.unsqueeze(1)
    if prepared_h:
        perm = torch.cat(
            (
                torch.arange(0, 64, 2, device=hadamard.device),
                torch.arange(1, 64, 2, device=hadamard.device),
                torch.arange(64, 128, device=hadamard.device),
            )
        )
        hadamard = hadamard.index_select(0, perm).contiguous()

    executor = check_accuracy(
        fused_indexer_k_norm_rope_hadamard_quant,
        args=(
            k_proj,
            norm_w,
            norm_b,
            1e-5,
            positions if apply_rope else None,
            cos_sin if apply_rope else None,
            hadamard if use_hadamard else None,
        ),
        kwargs={
            "is_rms_norm": False,
            "is_neox_style": False,
            "do_quant": do_quant,
            "scale_dtype": torch.float32,
            "hadamard_is_prepared": prepared_h,
        },
        standard=QUANT_STANDARD,
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
def test_fused_indexer_k_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.indexer import (
        fused_indexer_k_norm_rope_hadamard_quant,
    )

    k_proj, norm_w, norm_b, positions, cos_sin, hadamard = generate_test_data(4)
    with pytest.raises(ValueError, match="Expected k_proj of shape"):
        fused_indexer_k_norm_rope_hadamard_quant(k_proj[:, :64], norm_w)
    with pytest.raises(ValueError, match="Expected finite positive eps"):
        fused_indexer_k_norm_rope_hadamard_quant(
            k_proj, norm_w, norm_b, 0.0, positions, cos_sin
        )
    with pytest.raises(ValueError, match="hadamard_is_prepared=True"):
        fused_indexer_k_norm_rope_hadamard_quant(
            k_proj,
            norm_w,
            norm_b,
            1e-6,
            positions,
            cos_sin,
            hadamard,
            is_neox_style=True,
            hadamard_is_prepared=True,
        )
    with pytest.raises(ValueError, match="hadamard_is_prepared=True"):
        fused_indexer_k_norm_rope_hadamard_quant(
            k_proj,
            norm_w,
            norm_b,
            1e-6,
            None,
            None,
            hadamard,
            is_neox_style=False,
            hadamard_is_prepared=True,
        )


@pytest.mark.parametrize(
    "use_hadamard,is_neox_style",
    [
        pytest.param(True, True, id="neox-hadamard"),
        pytest.param(False, False, id="interleave-no-hadamard"),
    ],
)
def test_fused_indexer_k_small_magnitude_fp16_scale(use_hadamard, is_neox_style):
    """Small post-norm BF16 activations must not underflow FP16 scales to zero."""
    from sgl_kernel_npu.operators.indexer import (
        fused_indexer_k_norm_rope_hadamard_quant,
    )

    k_proj, norm_w, _, positions, cos_sin, hadamard = generate_test_data(19)
    # With eps=1e-6 (rstd ~ 1e3 when ||k|| << sqrt(eps)), scaling k_proj by 3e-7 and 5e-10
    # yields post-RMSNorm BF16 activations around ~3e-4 and ~5e-7 respectively.
    k_proj = k_proj.clone()
    k_proj[0] = (k_proj[0].float() * 3e-7).to(torch.bfloat16)
    k_proj[1] = (k_proj[1].float() * 5e-10).to(torch.bfloat16)
    k_proj[2].zero_()

    h_arg = hadamard if use_hadamard else None
    check_accuracy(
        fused_indexer_k_norm_rope_hadamard_quant,
        args=(k_proj, norm_w, None, 1e-6, positions, cos_sin, h_arg),
        kwargs={
            "is_rms_norm": True,
            "is_neox_style": is_neox_style,
            "do_quant": True,
            "scale_dtype": torch.float16,
        },
        standard=QUANT_STANDARD,
    )

    k_int8, k_scale = fused_indexer_k_norm_rope_hadamard_quant(
        k_proj,
        norm_w,
        None,
        1e-6,
        positions,
        cos_sin,
        h_arg,
        is_rms_norm=True,
        is_neox_style=is_neox_style,
        do_quant=True,
        scale_dtype=torch.float16,
        impl="triton",
    )
    fp16_tiny = torch.finfo(torch.float16).tiny
    assert k_scale.dtype == torch.float16
    assert torch.isfinite(k_scale).all()
    assert (k_scale >= fp16_tiny).all()
    assert (k_int8[0] != 0).any()
    dequant_row0 = k_int8[0, 0].float() * k_scale[0].float()
    assert (dequant_row0 != 0).any()
    assert torch.all(k_int8[2] == 0)
    assert k_scale[2].item() == 1.0
