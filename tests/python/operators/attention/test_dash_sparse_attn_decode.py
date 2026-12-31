"""DASH decode attention over paged KV; one query token per request.

Production shape follows Unlimited-OCR-2's MHA attention (10 heads, head_dim
128, block size 32, local window 4); the edge case keeps the same Triton
constraints with the minimum head count and dimension. ``output`` is a mutable
keyword buffer, so ``check_accuracy`` clones it for the reference
implementation.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(2, 10, 128, 256, True, 4)]


def generate_data(batch, heads, dim, seq_len, with_bias, local_blocks, topk):
    block_size = 32
    pages_per_req = (seq_len + block_size - 1) // block_size
    num_pages = batch * pages_per_req
    q = torch.randn(batch, heads, dim, dtype=torch.bfloat16) * 0.1
    k = torch.randn(num_pages, block_size, heads, dim, dtype=torch.bfloat16) * 0.1
    v = torch.randn_like(k) * 0.1
    block_table = torch.randperm(num_pages).reshape(batch, pages_per_req)
    block_table = block_table.to(torch.int32)
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32)
    slots = torch.full((batch, topk), -1, dtype=torch.int32)
    for r in range(batch):
        valid = min(pages_per_req, topk)
        slots[r, :valid] = torch.arange(valid, dtype=torch.int32)
    # The Triton decode path requires shared router rows. Build the head view
    # with an explicit zero stride even when heads == 1, where expand() would
    # keep a nonzero stride and make auto fall back to torch_native.
    topk_idx = torch.as_strided(
        slots,
        (heads, batch, topk),
        (0, slots.stride(0), slots.stride(1)),
    )
    assert topk_idx.stride(0) == 0
    bias = None
    if with_bias:
        bias_slots = torch.randn(batch, topk, dtype=torch.float32)
        bias = torch.as_strided(
            bias_slots,
            (heads, batch, topk),
            (0, bias_slots.stride(0), bias_slots.stride(1)),
        )
        assert bias.stride(0) == 0
    output = torch.empty_like(q)
    return (
        q,
        k,
        v,
        topk_idx,
        bias,
        block_table,
        seq_lens,
        output,
        heads,
        0.125,
        local_blocks,
    )


@pytest.mark.parametrize(
    "batch,heads,dim,seq_len,with_bias,local_blocks",
    [
        pytest.param(
            2,
            10,
            128,
            256,
            True,
            4,
            id="unlimited-ocr2-decode-b2-mha10-d128-local4",
        ),
        pytest.param(1, 1, 32, 40, False, 1, id="edge-minimal-mha-d32"),
    ],
)
def test_dash_sparse_attn_decode(batch, heads, dim, seq_len, with_bias, local_blocks):
    from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

    topk = 8
    perf_shape_entry = (batch, heads, dim, seq_len, with_bias, local_blocks)
    q, k, v, topk_idx, bias, block_table, seq_lens, output, _, _, _ = generate_data(
        batch, heads, dim, seq_len, with_bias, local_blocks, topk
    )
    executor = check_accuracy(
        dash_sparse_attn_decode,
        args=(
            q,
            k,
            v,
            topk_idx,
            bias,
            block_table,
            seq_lens,
            heads,
            dim**-0.5,
        ),
        kwargs={
            "output": output,
            "decode_query_len": 1,
            "local_blocks": local_blocks,
            "sparse_block_size": 32,
        },
        mutable_kwargs=("output",),
    )
    check_performance(executor, enable_perf=perf_shape_entry in perf_shape)


def _generate_strided_decode_data(case, batch=2, heads=4, dim=128, topk=16):
    bs = 32
    seq_lens_list = [256, 300]
    pages_per_req = (max(seq_lens_list) + bs - 1) // bs
    max_blocks = pages_per_req + 2
    num_pages = batch * max_blocks + 16
    torch.manual_seed(77)
    q = torch.randn(batch, heads, dim, dtype=torch.bfloat16) * 0.4
    k = torch.randn(num_pages, bs, heads, dim, dtype=torch.bfloat16) * 0.4
    v = torch.randn(num_pages, bs, heads, dim, dtype=torch.bfloat16) * 0.4
    block_table = torch.zeros(batch, max_blocks, dtype=torch.int32)
    for r in range(batch):
        block_table[r, :pages_per_req] = torch.randperm(num_pages)[:pages_per_req]
    if case == "noncontiguous-v":
        # Same shape/dtype as k_cache, different strides.
        v_buf = torch.randn(num_pages, heads, bs, dim, dtype=torch.bfloat16) * 0.4
        v = v_buf.transpose(1, 2)
        assert v.shape == k.shape and not v.is_contiguous()
    if case == "strided-seq-lens":
        seq_buf = torch.zeros(batch, 16, dtype=torch.int32)
        seq_buf[:, 0] = torch.tensor(seq_lens_list, dtype=torch.int32)
        seq_lens = seq_buf[:, 0]
        assert seq_lens.stride(0) == 16
    else:
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)

    # Non -1 padding inside slots so real_topk is distinguishable from -1 masks.
    slots = torch.zeros(batch, topk, dtype=torch.int32)
    for r in range(batch):
        for s in range(topk):
            slots[r, s] = (s * 2 + r) % pages_per_req
    topk_idx = torch.as_strided(
        slots, (heads, batch, topk), (0, slots.stride(0), slots.stride(1))
    )
    bias_slots = torch.randn(batch, topk, dtype=torch.float32) * 1.5
    bias = torch.as_strided(
        bias_slots,
        (heads, batch, topk),
        (0, bias_slots.stride(0), bias_slots.stride(1)),
    )
    return q, k, v, topk_idx, bias, block_table, seq_lens, heads


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("noncontiguous-v", id="triton-noncontiguous-v-cache"),
        pytest.param("strided-seq-lens", id="triton-strided-seq-lens"),
        pytest.param("real-topk-slots", id="auto-real-topk-skips-tail-slots"),
    ],
)
def test_dash_sparse_attn_decode_strides_and_real_topk(case):
    from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

    local_blocks, dim = 1, 128
    q, k, v, topk_idx, bias, block_table, seq_lens, heads = (
        _generate_strided_decode_data(case)
    )
    output = torch.empty_like(q)
    kwargs = {
        "output": output,
        "decode_query_len": 1,
        "local_blocks": local_blocks,
        "sparse_block_size": 32,
    }
    if case == "real-topk-slots":
        kwargs["real_topk"] = 4
        # Default impl selection (auto) vs torch_native: auto picks Triton here
        # and must produce the same active-slot result as torch_native.
        executor = check_accuracy(
            dash_sparse_attn_decode,
            args=(
                q,
                k,
                v,
                topk_idx,
                bias,
                block_table,
                seq_lens,
                heads,
                dim**-0.5,
            ),
            kwargs=kwargs,
            mutable_kwargs=("output",),
            standard={"torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2)},
        )
    else:
        executor = check_accuracy(
            dash_sparse_attn_decode,
            args=(
                q,
                k,
                v,
                topk_idx,
                bias,
                block_table,
                seq_lens,
                heads,
                dim**-0.5,
            ),
            kwargs=kwargs,
            mutable_kwargs=("output",),
            impl="triton",
            impl_ref="torch_native",
            standard={"torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2)},
        )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
def test_dash_sparse_attn_decode_rejects_triton_topk_above_limit():
    from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

    batch, heads, dim, seq_len, topk = 1, 1, 32, 128, 65
    local_blocks = 1
    q, k, v, topk_idx, bias, block_table, seq_lens, output, _, _, _ = generate_data(
        batch, heads, dim, seq_len, False, local_blocks, topk
    )
    with pytest.raises(ValueError):
        dash_sparse_attn_decode(
            q,
            k,
            v,
            topk_idx,
            bias,
            block_table,
            seq_lens,
            heads,
            dim**-0.5,
            output,
            1,
            local_blocks=local_blocks,
            sparse_block_size=32,
            impl="triton",
        )
