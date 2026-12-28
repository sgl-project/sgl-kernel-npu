"""DASH decode attention over paged KV; one query token per request.

Production shape follows Unlimited-OCR-2's MHA attention (32 heads, head_dim
128, block size 32); the edge case keeps the same Triton constraints with the
minimum head count and dimension. ``output`` is a mutable keyword buffer, so
``check_accuracy`` clones it for the reference implementation.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(2, 32, 128, 256, True)]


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
    topk_idx = slots.unsqueeze(0).expand(heads, batch, topk)
    bias = None
    if with_bias:
        bias = torch.randn(1, batch, topk, dtype=torch.float32).expand(
            heads, batch, topk
        )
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
    "batch,heads,dim,seq_len,with_bias",
    [
        pytest.param(
            2,
            32,
            128,
            256,
            True,
            id="unlimited-ocr2-decode-b2-mha32-d128",
        ),
        pytest.param(1, 1, 32, 40, False, id="edge-minimal-mha-d32"),
    ],
)
def test_dash_sparse_attn_decode(batch, heads, dim, seq_len, with_bias):
    from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

    topk = 8
    local_blocks = 1
    perf_shape_entry = (batch, heads, dim, seq_len, with_bias)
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
