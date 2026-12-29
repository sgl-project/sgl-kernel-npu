"""DASH prefill attention over paged KV (torch_native reference path).

Production shape follows Unlimited-OCR-2's MHA prefill (32 heads, head_dim
128, block size 32, local window 1); the edge case uses one head and a minimal
block. The torch_native implementation is the prefill reference, so this test
checks the public operator's output contract and softmax normalization without
maintaining a second reference implementation.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.common import get_test_impls, make_executor, require_test_impl
from tests.python.utils.performance import check_performance

perf_shape = [(2, 32, 128, 32, 1, True)]


def generate_data(
    prefix_lens, q_lens, heads, dim, block_size, local_blocks, topk, with_bias
):
    max_pages = max(
        (p + q + block_size - 1) // block_size for p, q in zip(prefix_lens, q_lens)
    )
    total_pages = sum(
        (p + q + block_size - 1) // block_size for p, q in zip(prefix_lens, q_lens)
    )
    total_q = sum(q_lens)
    q = torch.randn(total_q, heads, dim, dtype=torch.bfloat16) * 0.1
    k = torch.randn(total_pages, block_size, heads, dim, dtype=torch.bfloat16) * 0.1
    v = torch.randn_like(k) * 0.1
    pages = [torch.randperm(total_pages) for _ in range(len(prefix_lens))]
    block_table = torch.stack([p[:max_pages] for p in pages]).to(torch.int32)
    cu = [0]
    for q_len in q_lens:
        cu.append(cu[-1] + q_len)
    cu_t = torch.tensor(cu, dtype=torch.int32)
    prefix_t = torch.tensor(prefix_lens, dtype=torch.int32)
    seq = [p + q for p, q in zip(prefix_lens, q_lens)]
    seq_t = torch.tensor(seq, dtype=torch.int32)
    slots = torch.full((total_q, topk), -1, dtype=torch.int32)
    for row in range(total_q):
        slots[row, : min(topk, max_pages)] = torch.arange(
            min(topk, max_pages), dtype=torch.int32
        )
    topk_idx = slots.unsqueeze(0).expand(heads, total_q, topk)
    bias = None
    if with_bias:
        bias = torch.randn(1, total_q, topk, dtype=torch.float32).expand(
            heads, total_q, topk
        )
    output = torch.empty_like(q)
    return (
        q,
        k,
        v,
        topk_idx,
        bias,
        block_table,
        cu_t,
        seq_t,
        prefix_t,
        output,
    )


@pytest.mark.parametrize(
    "prefix_lens,q_lens,heads,dim,block_size,local_blocks,with_bias",
    [
        pytest.param(
            [0, 32],
            [2, 2],
            32,
            128,
            32,
            1,
            True,
            id="unlimited-ocr2-prefill-2reqs-mha32-d128",
        ),
        pytest.param([0], [1], 1, 8, 2, 0, False, id="edge-single-head-minimal-block"),
    ],
)
def test_dash_sparse_attn_prefill(
    prefix_lens,
    q_lens,
    heads,
    dim,
    block_size,
    local_blocks,
    with_bias,
):
    from sgl_kernel_npu.operators.attention import dash_sparse_attn_prefill

    topk = 4
    case = (len(prefix_lens), heads, dim, block_size, local_blocks, with_bias)
    data = generate_data(
        prefix_lens, q_lens, heads, dim, block_size, local_blocks, topk, with_bias
    )
    q, k, v, topk_idx, bias, block_table, cu, seq, prefix, _ = data
    impl, _ = get_test_impls()
    require_test_impl(dash_sparse_attn_prefill, impl)
    actual = torch.empty_like(q)
    dash_sparse_attn_prefill(
        q,
        k,
        v,
        topk_idx,
        bias,
        block_table,
        cu,
        seq,
        prefix,
        sum(q_lens),
        heads,
        0.125,
        actual,
        local_blocks=local_blocks,
        sparse_block_size=block_size,
        impl=impl,
    )
    assert actual.shape == q.shape
    assert actual.dtype == q.dtype
    assert bool(torch.isfinite(actual).all().item())

    constant_v = torch.full_like(v, 0.5)
    constant_out = torch.empty_like(q)
    dash_sparse_attn_prefill(
        q,
        k,
        constant_v,
        topk_idx,
        bias,
        block_table,
        cu,
        seq,
        prefix,
        sum(q_lens),
        heads,
        0.125,
        constant_out,
        local_blocks=local_blocks,
        sparse_block_size=block_size,
        impl=impl,
    )
    torch.testing.assert_close(
        constant_out, torch.full_like(constant_out, 0.5), atol=5e-2, rtol=5e-2
    )

    perf_data = generate_data(
        prefix_lens, q_lens, heads, dim, block_size, local_blocks, topk, with_bias
    )
    (q, k, v, topk_idx, bias, block_table, cu, seq, prefix, output) = perf_data
    executor = make_executor(
        dash_sparse_attn_prefill,
        args=(
            q,
            k,
            v,
            topk_idx,
            bias,
            block_table,
            cu,
            seq,
            prefix,
            sum(q_lens),
            heads,
            0.125,
        ),
        kwargs={
            "output": output,
            "local_blocks": local_blocks,
            "sparse_block_size": block_size,
        },
        impl=impl,
        impl_ref=impl,
    )
    check_performance(executor, enable_perf=case in perf_shape)
