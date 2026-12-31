"""DASH prefill attention over paged KV (torch_native path).

Production shape follows Unlimited-OCR-2's MHA prefill (10 heads, head_dim
128, block size 32, local window 4); the edge cases cover the minimal shape and
query rows crossing a block boundary. An independent CPU dense reference
validates the selected-block, causal/live, local-window and bias semantics; the
constant-V check additionally validates softmax normalization.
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

perf_shape = [(2, 10, 128, 32, 4, True)]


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
        # Keep block 0 selected so every row has a visible remote/local token
        # and the bias/mask boundary is exercised; fill the remaining slots
        # with random logical blocks and leave the tail padded with -1.
        slots[row, 0] = 0
        if topk > 1 and max_pages > 1:
            rest = torch.randperm(max_pages - 1)[: min(topk - 1, max_pages - 1)]
            slots[row, 1 : 1 + rest.numel()] = (rest + 1).to(torch.int32)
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


def reference_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    prefix_lens,
    q_lens,
    local_blocks,
    sparse_block_size,
    sm_scale,
):
    """Independent CPU dense reference for DASH prefill semantics."""
    q_cpu = q.detach().cpu().float()
    k_cpu = k_cache.detach().cpu().float()
    v_cpu = v_cache.detach().cpu().float()
    table = block_table.detach().cpu().long()
    idx = topk_idx[0].detach().cpu().long()
    bias = None if blk_bias is None else blk_bias[0].detach().cpu().float()

    total_q, heads, _ = q_cpu.shape
    bs = sparse_block_size
    out = torch.zeros_like(q_cpu)
    cu = [0]
    for q_len in q_lens:
        cu.append(cu[-1] + q_len)
    assert cu[-1] == total_q

    for r, q_len in enumerate(q_lens):
        for row in range(cu[r], cu[r + 1]):
            q_pos = prefix_lens[r] + (row - cu[r])
            kv_len = q_pos + 1
            q_blk = q_pos // bs
            local_start = max(0, q_pos - local_blocks * bs + 1)
            positions = {}

            for slot in range(idx.shape[1]):
                blk = int(idx[row, slot])
                if blk < 0 or blk >= table.shape[1]:
                    continue
                for off in range(bs):
                    pos = blk * bs + off
                    if pos < local_start and pos < kv_len:
                        positions[pos] = (
                            float(bias[row, slot]) if bias is not None else 0.0
                        )

            for blk in range(max(0, q_blk - local_blocks), q_blk + 1):
                if blk >= table.shape[1]:
                    continue
                for off in range(bs):
                    pos = blk * bs + off
                    if local_start <= pos <= q_pos and pos < kv_len:
                        positions.setdefault(pos, 0.0)

            if not positions:
                continue
            keys = []
            vals = []
            biases = []
            for pos, bias_val in positions.items():
                blk, off = divmod(pos, bs)
                page = int(table[r, blk])
                keys.append(k_cpu[page, off])
                vals.append(v_cpu[page, off])
                biases.append(bias_val)
            keys = torch.stack(keys)  # [P, heads, D]
            vals = torch.stack(vals)
            bias_t = torch.tensor(biases, dtype=torch.float32, device="cpu")
            for head in range(heads):
                logits = torch.einsum("d,pd->p", q_cpu[row, head], keys[:, head, :])
                logits = logits * sm_scale + bias_t
                probs = torch.softmax(logits, dim=0)
                out[row, head] = torch.einsum("p,pd->d", probs, vals[:, head, :])

    return out.to(dtype=q.dtype, device=q.device)


@pytest.mark.parametrize(
    "prefix_lens,q_lens,heads,dim,block_size,local_blocks,with_bias",
    [
        pytest.param(
            [0, 32],
            [2, 2],
            10,
            128,
            32,
            4,
            True,
            id="unlimited-ocr2-prefill-2reqs-mha10-d128-local4",
        ),
        pytest.param([0], [1], 1, 8, 2, 0, False, id="edge-single-head-minimal-block"),
        pytest.param(
            [3],
            [4],
            2,
            16,
            4,
            1,
            True,
            id="block-boundary-bias",
        ),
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
    cu_host = [0]
    for q_len in q_lens:
        cu_host.append(cu_host[-1] + q_len)
    impl, _ = get_test_impls()
    require_test_impl(dash_sparse_attn_prefill, impl)
    accuracy_checked = get_skip_acc_check() is not True
    if accuracy_checked:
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
            cu_seqlens_q_host=cu_host,
            prefix_lens_host=prefix_lens,
            impl=impl,
        )
        assert actual.shape == q.shape
        assert actual.dtype == q.dtype
        assert bool(torch.isfinite(actual).all().item())
        expected = reference_prefill(
            q,
            k,
            v,
            topk_idx,
            bias,
            block_table,
            prefix_lens,
            q_lens,
            local_blocks,
            block_size,
            0.125,
        )
        assert_accuracy(actual, expected)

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
            cu_seqlens_q_host=cu_host,
            prefix_lens_host=prefix_lens,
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
            "cu_seqlens_q_host": cu_host,
            "prefix_lens_host": prefix_lens,
        },
        impl=impl,
        impl_ref="independent_dense_reference",
        accuracy_checked=accuracy_checked,
    )
    check_performance(executor, enable_perf=case in perf_shape)


def test_dash_sparse_attn_prefill_empty_row():
    from sgl_kernel_npu.operators.attention import dash_sparse_attn_prefill

    prefix_lens, q_lens = [0], [1]
    heads, dim, block_size, local_blocks, topk = 1, 8, 2, 0, 4
    data = generate_data(
        prefix_lens, q_lens, heads, dim, block_size, local_blocks, topk, False
    )
    q, k, v, topk_idx, bias, block_table, cu, seq, prefix, _ = data
    topk_idx[0].fill_(-1)
    impl, _ = get_test_impls()
    require_test_impl(dash_sparse_attn_prefill, impl)
    if bool(get_skip_acc_check()):
        return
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
        cu_seqlens_q_host=[0, 1],
        prefix_lens_host=prefix_lens,
        impl=impl,
    )
    assert_accuracy(actual, torch.zeros_like(actual))
