"""DASH prefill attention over paged KV (torch fallback only).

Production shape follows Unlimited-OCR-2's MHA prefill (32 heads, head_dim
128, block size 32, local window 1); the edge case uses one head and a minimal
block. The reference gathers the dense logical block prefix directly and uses
float32 score math, then compares with the public torch_native implementation.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_test_impl,
)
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


def _reference_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    cu_seqlens_q,
    prefix_lens,
    local_blocks,
    sparse_block_size,
    sm_scale,
):
    """Dense logical-prefix reference with float32 scores."""
    out = torch.empty_like(q)
    cu = cu_seqlens_q.tolist()
    prefixes = prefix_lens.tolist()
    heads = q.shape[1]
    dim = q.shape[2]
    bs = sparse_block_size
    idx_all = topk_idx[0]
    bias_all = None if blk_bias is None else blk_bias[0]
    for r in range(len(cu) - 1):
        base = prefixes[r]
        for row in range(cu[r], cu[r + 1]):
            q_pos = base + (row - cu[r])
            ls = max(0, q_pos - local_blocks * bs + 1)
            qb = q_pos // bs
            num_blocks = qb + 1
            pages = block_table[r, :num_blocks].to(torch.int64)
            k_blocks = k_cache.index_select(0, pages).reshape(
                num_blocks * bs, heads, dim
            )
            v_blocks = v_cache.index_select(0, pages).reshape(
                num_blocks * bs, heads, dim
            )
            pos = torch.arange(num_blocks * bs, device=q.device)
            ids = idx_all[row].to(torch.int64)
            valid = (ids >= 0) & (ids < num_blocks)
            selected = torch.zeros(num_blocks, dtype=torch.bool, device=q.device)
            block_bias = torch.zeros(num_blocks, dtype=torch.float32, device=q.device)
            if valid.any():
                selected[ids[valid]] = True
                if bias_all is not None:
                    for bid, value in zip(
                        ids[valid].tolist(), bias_all[row][valid].tolist()
                    ):
                        block_bias[bid] = value
            remote = (pos < ls) & selected.repeat_interleave(bs)
            local = (pos >= ls) & (pos <= q_pos)
            allow = remote | local
            logits = (
                torch.einsum("hd,nhd->hn", q[row].float(), k_blocks.float()) * sm_scale
            )
            if bias_all is not None:
                logits = (
                    logits
                    + (block_bias.repeat_interleave(bs) * remote.float())[None, :]
                )
            logits = logits.masked_fill(~allow[None, :], float("-inf"))
            if not allow.any():
                logits = torch.zeros_like(logits)
            probs = torch.softmax(logits, dim=-1).to(q.dtype)
            v_h = v_blocks.permute(1, 0, 2)
            out[row] = torch.bmm(probs.unsqueeze(0), v_h).squeeze(0).to(out.dtype)
    return out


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
    q, k, v, topk_idx, bias, block_table, cu, seq, prefix, output = data
    impl, _ = get_test_impls()
    require_test_impl(dash_sparse_attn_prefill, impl)
    skip_accuracy = bool(get_skip_acc_check())
    if not skip_accuracy:
        reference = _reference_prefill(
            q,
            k,
            v,
            topk_idx,
            bias,
            block_table,
            cu,
            prefix,
            local_blocks,
            block_size,
            0.125,
        )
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
        assert_accuracy(actual, reference)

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
        accuracy_checked=not skip_accuracy,
    )
    check_performance(executor, enable_perf=case in perf_shape)
