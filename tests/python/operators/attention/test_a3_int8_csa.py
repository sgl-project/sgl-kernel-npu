"""A3 INT8 public writer and reader contracts."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators import attention, mem_cache
from sgl_kernel_npu.operators.utils.cann import detect_cann_version
from sgl_kernel_npu.operators.utils.generation import is_ascend_a3

IMPL = "cann_ops_transformer_a3_int8"


@pytest.fixture(autouse=True)
def require_a3():
    if detect_cann_version() != "9.2.0" or not is_ascend_a3():
        pytest.skip("Requires the CANN 9.2.0 A3 INT8 bundle")


def _pool(page_size, value):
    # Exactly representable NoPE scale. The RoPE tail must not be quantized.
    x = torch.full((page_size, 512), value, dtype=torch.bfloat16, device="cpu")
    x[:, :448:64] = -127
    x[:, 448:] = 0.375
    cache = torch.full((2, page_size, 1, 608), 55, dtype=torch.int8, device="npu")
    slots = torch.arange(page_size, 2 * page_size, dtype=torch.int32)
    slots[-1] = -1
    mem_cache.kv_compress_epilog(
        cache, x.npu(), slots.npu(), quant_mode="int8_bf16", impl=IMPL
    )
    raw = cache.cpu()
    assert (raw[0] == 55).all() and (raw[1, -1] == 55).all()
    rows = raw[1, :-1, 0]
    assert torch.equal(rows[:, :128].view(torch.bfloat16), x[:-1, 448:])
    assert torch.equal(rows[:, 128:576], x[:-1, :448].to(torch.int8))
    assert (rows[:, 576:590].view(torch.bfloat16) == 1).all()
    assert not rows[:, 590:].any()
    return cache, x[0].float()


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_a3_int8_sink_normalizes_window_and_compressed_rows_once(ratio):
    window, win_row = _pool(128, 3)
    q = torch.zeros(1, 64, 512, dtype=torch.bfloat16, device="npu")
    table = torch.tensor([[1]], dtype=torch.int32).npu()
    common = dict(
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32).npu(),
        seqused_ori_kv=torch.tensor([9], dtype=torch.int32).npu(),
        layout_q="TND",
        layout_kv="PA_BBND",
        quant_mode=1,
        rope_head_dim=64,
        cmp_ratio=ratio or 1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        cmp_mask_mode=3 if ratio else 0,
        impl=IMPL,
    )
    pages = dict(ori_kv=window, ori_block_table=table)
    numerator = 9 * win_row
    count = 9
    if ratio:
        compressed, row = _pool(128 // ratio, -5)
        indices = torch.full((1, 1, 512), -1, dtype=torch.int32)
        indices[0, 0, :2] = torch.tensor([1, 3])
        common.update(seqused_cmp_kv=common["seqused_ori_kv"] // ratio)
        if ratio == 2:
            common.update(cmp_residual_kv=common["seqused_ori_kv"] % ratio)
        pages.update(
            cmp_kv=compressed, cmp_sparse_indices=indices.npu(), cmp_block_table=table
        )
        numerator += 2 * row
        count += 2
    metadata = attention.mixed_quant_sparse_flash_mla_metadata(
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        batch_size=1,
        has_ori_kv=True,
        has_cmp_kv=bool(ratio),
        cmp_topk=512 if ratio else 0,
        **common,
    )
    sink = torch.linspace(-2, 3, 64, device="cpu")
    out, lse = attention.mixed_quant_sparse_flash_mla(
        q,
        sinks=sink.npu(),
        softmax_scale=512**-0.5,
        topk_value_mode=1,
        return_softmax_lse=True,
        metadata=metadata,
        **pages,
        **common,
    )
    # With zero logits each visible key has weight 1, and the sink has exp(sink).
    denominator = count + sink.exp()
    torch.testing.assert_close(lse.cpu()[0, 0], denominator.log(), rtol=0, atol=0.002)
    # BF16 spacing is 0.5 at magnitude 78, but only 0.001953125 at 0.375.
    # Check one representable step per element rather than a fixed tolerance.
    expected = (numerator / denominator[:, None]).bfloat16()
    actual = out.cpu()[0]
    lower = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
    upper = torch.nextafter(expected, torch.full_like(expected, torch.inf))
    assert ((lower <= actual) & (actual <= upper)).all()
