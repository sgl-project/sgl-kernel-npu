import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Representative production shapes monitored for performance regressions:
# (bs, n_heads, is_neox_style)
PERF_CASES = {
    (16, 32, False),  # GLM-5 / GLM-5.2 decode batch 16 with 32 interleaved heads.
    (16, 64, True),  # DeepSeek-V3.2 decode batch 16 with 64 NeoX heads.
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


def generate_test_data(bs: int, n_heads: int, *, zero_row: bool = False):
    torch.manual_seed(2026)
    q = torch.randn(bs, n_heads, 128, dtype=torch.bfloat16)
    if zero_row and bs > 0:
        q[0, 0].zero_()
    max_pos = max(bs * 4, 64)
    angles = torch.randn(max_pos, 32, dtype=torch.float32)
    cos_sin = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).to(
        torch.bfloat16
    )
    positions = (torch.arange(bs, dtype=torch.int64) * 3) % max_pos
    hadamard = _make_hadamard_128()
    return q, positions, cos_sin, hadamard


@pytest.mark.parametrize(
    "bs,n_heads,is_neox_style",
    [
        # Production decode: GLM-5 / GLM-5.2 32-head interleaved indexer.
        pytest.param(16, 32, False, id="glm5-decode-b16-h32-interleave"),
        # Production TP16 early-sharded decode: 1 token per rank, 32 heads.
        pytest.param(1, 32, False, id="glm5-tp16-sharded-decode-b1-h32"),
        # Production decode: DeepSeek-V3.2 64-head NeoX indexer.
        pytest.param(16, 64, True, id="dsv32-decode-b16-h64-neox"),
        # Edge case: n_heads not a multiple of 16 exercises _q_full_generic_kernel & tail mask.
        pytest.param(7, 8, False, id="edge-non16-heads-b7-h8-tail"),
    ],
)
def test_fused_indexer_q_rope_hadamard_quant(bs, n_heads, is_neox_style):
    from sgl_kernel_npu.operators.indexer import fused_indexer_q_rope_hadamard_quant

    q, positions, cos_sin, hadamard = generate_test_data(
        bs, n_heads, zero_row=(bs == 7)
    )
    # Match SGLang production pool behavior: pre-permute Hadamard once for interleaved RoPE.
    prepared_h = not is_neox_style
    if prepared_h:
        hadamard = torch.cat(
            (hadamard[0:64:2], hadamard[1:64:2], hadamard[64:128]), dim=0
        ).contiguous()
    executor = check_accuracy(
        fused_indexer_q_rope_hadamard_quant,
        args=(q, positions, cos_sin, hadamard),
        kwargs={
            "is_neox_style": is_neox_style,
            "do_quant": True,
            "scale_dtype": torch.float16,
            "hadamard_is_prepared": prepared_h,
        },
        standard=QUANT_STANDARD,
    )
    enable_perf = (bs, n_heads, is_neox_style) in PERF_CASES
    check_performance(executor, enable_perf=enable_perf)


def test_fused_indexer_q_empty_batch():
    """Empty TP-shard slice returns empty tensors without launching device tasks."""
    from sgl_kernel_npu.operators.indexer import fused_indexer_q_rope_hadamard_quant

    q, positions, cos_sin, hadamard = generate_test_data(0, 32)
    check_accuracy(
        fused_indexer_q_rope_hadamard_quant,
        args=(q, positions, cos_sin, hadamard),
        kwargs={"is_neox_style": True, "do_quant": True, "scale_dtype": torch.float16},
        standard=QUANT_STANDARD,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "apply_rope,do_quant,use_hadamard,prepared_h,scale_dtype",
    [
        pytest.param(
            True, True, True, False, torch.float16, id="interleave-unprepared-hadamard"
        ),
        pytest.param(
            True, True, True, True, torch.float16, id="interleave-prepermuted-hadamard"
        ),
        pytest.param(False, True, True, False, torch.float32, id="skip-rope-fp32-scale"),
        pytest.param(True, True, False, False, torch.float16, id="rope-quant-no-hadamard"),
        pytest.param(True, False, False, False, torch.float16, id="rope-only-bf16"),
    ],
)
def test_fused_indexer_q_extra_modes(
    apply_rope, do_quant, use_hadamard, prepared_h, scale_dtype
):
    from sgl_kernel_npu.operators.indexer import fused_indexer_q_rope_hadamard_quant

    q, positions, cos_sin, hadamard = generate_test_data(5, 16, zero_row=True)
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
        fused_indexer_q_rope_hadamard_quant,
        args=(
            q,
            positions if apply_rope else None,
            cos_sin if apply_rope else None,
            hadamard if use_hadamard else None,
        ),
        kwargs={
            "is_neox_style": False,
            "do_quant": do_quant,
            "scale_dtype": scale_dtype,
            "hadamard_is_prepared": prepared_h,
        },
        standard=QUANT_STANDARD,
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
def test_fused_indexer_q_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.indexer import fused_indexer_q_rope_hadamard_quant

    q, positions, cos_sin, hadamard = generate_test_data(2, 16)
    with pytest.raises(ValueError, match="Expected q of shape"):
        fused_indexer_q_rope_hadamard_quant(q[..., :64], positions, cos_sin)
    with pytest.raises(ValueError, match="both be provided or both be None"):
        fused_indexer_q_rope_hadamard_quant(q, positions, None)
    with pytest.raises(ValueError, match="hadamard_is_prepared=True"):
        fused_indexer_q_rope_hadamard_quant(
            q,
            positions,
            cos_sin,
            hadamard,
            is_neox_style=True,
            hadamard_is_prepared=True,
        )
    with pytest.raises(ValueError, match="hadamard_is_prepared=True"):
        fused_indexer_q_rope_hadamard_quant(
            q,
            None,
            None,
            hadamard,
            is_neox_style=False,
            hadamard_is_prepared=True,
        )

    out, scale = fused_indexer_q_rope_hadamard_quant(q, do_quant=False, impl="triton")
    assert scale is None
    assert out.data_ptr() != q.data_ptr()
    assert torch.equal(out, q)
