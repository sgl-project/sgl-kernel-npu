"""DASH prefill block scores (torch fallback only).

Production case uses Unlimited-OCR-2's index width (128), block size 32 and two
requests; supplementary parametrized cases cover a minimal single row without
host lengths and a chunk (``off > 0``) straddling two requests. The reference
computes each kept (query row, block column) dot product directly from ``keep``
and the page table, without width cropping.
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

perf_shape = [([32, 64], [2, 2], 128, 8, 32, 1, True, 0, 4)]


def generate_data(
    prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts, off, n
):
    total_q = sum(q_lens)
    pages_per_req = [
        (p + q + block_size - 1) // block_size for p, q in zip(prefix_lens, q_lens)
    ]
    max_pages = max(pages_per_req)
    total_pages = sum(pages_per_req)
    idx_q = torch.randn(total_q, dim, dtype=torch.bfloat16) * 0.1
    k_bar = torch.randn(total_pages, dim, dtype=torch.float32) * 0.1
    block_table = torch.stack(
        [torch.randperm(total_pages)[:max_pages] for _ in prefix_lens]
    ).to(torch.int32)
    req = torch.cat(
        [torch.full((q_len,), r, dtype=torch.int64) for r, q_len in enumerate(q_lens)]
    )
    cu = [0]
    for q_len in q_lens:
        cu.append(cu[-1] + q_len)
    cu_t = torch.tensor(cu, dtype=torch.int64)
    seq = [p + q for p, q in zip(prefix_lens, q_lens)]
    ctx_t = torch.tensor(prefix_lens, dtype=torch.int64)
    seq_t = torch.tensor(seq, dtype=torch.int64)
    rows = torch.arange(total_q, dtype=torch.int64)
    q_blk = (ctx_t[req] + (rows - cu_t[req])) // block_size
    col = torch.arange(W, dtype=torch.int64)
    keep = (col[None, :] <= (q_blk - local_blocks)[:, None]) & (
        col[None, :] * block_size < seq_t[req][:, None]
    )
    # Pre-fill with a sentinel so an unwritten output element cannot pass by luck.
    out = torch.full((n, W), 123.0, dtype=torch.float32)
    return (
        idx_q,
        k_bar,
        block_table,
        req,
        keep,
        out,
        cu,
        prefix_lens if with_hosts else None,
        seq if with_hosts else None,
    )


def _reference_scores_rows(idx_q, k_bar, block_table, keep, cu, off, n, inv_sqrt_d):
    W = keep.shape[1]
    out_ref = torch.full((n, W), -1.0e9, dtype=torch.float32, device=idx_q.device)
    for r in range(len(cu) - 1):
        for row in range(max(off, cu[r]), min(off + n, cu[r + 1])):
            cols = keep[row].nonzero(as_tuple=True)[0]
            if cols.numel() == 0:
                continue
            pages = block_table[r, cols.to(block_table.device)].long()
            kb = k_bar.index_select(0, pages)
            qv = idx_q[row].float()[None, :].expand_as(kb)
            # Elementwise reduction per kept block rather than a cropped GEMM.
            vals = (qv * kb).sum(dim=-1) * inv_sqrt_d
            out_ref[row - off, cols] = vals.clamp(min=-1.0e4, max=1.0e4).to(
                out_ref.dtype
            )
    return out_ref


@pytest.mark.parametrize(
    "prefix_lens,q_lens,dim,W,block_size,local_blocks,with_hosts,off,n",
    [
        pytest.param(
            [32, 64],
            [2, 2],
            128,
            8,
            32,
            1,
            True,
            0,
            4,
            id="unlimited-ocr2-prefill-scores-2reqs-d128",
        ),
        pytest.param([0], [1], 8, 4, 2, 0, False, 0, 1, id="edge-single-row-d8"),
        # Interior chunk [off, off + n) = [1, 5) out of 6 total rows spans the
        # tail of request 0 and head of request 1.
        pytest.param(
            [32, 64],
            [3, 3],
            64,
            12,
            32,
            1,
            True,
            1,
            4,
            id="chunk-off1-n4-straddles-requests",
        ),
    ],
)
def test_dash_prefill_scores(
    prefix_lens,
    q_lens,
    dim,
    W,
    block_size,
    local_blocks,
    with_hosts,
    off,
    n,
):
    from sgl_kernel_npu.operators.attention import dash_prefill_scores

    case = (prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts, off, n)
    (
        idx_q,
        k_bar,
        block_table,
        req,
        keep,
        out,
        cu,
        context_host,
        seq_host,
    ) = generate_data(
        prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts, off, n
    )
    inv_sqrt_d = dim**-0.5
    impl, _ = get_test_impls()
    require_test_impl(dash_prefill_scores, impl)
    skip_accuracy = bool(get_skip_acc_check())
    if not skip_accuracy:
        reference = _reference_scores_rows(
            idx_q, k_bar, block_table, keep, cu, off, n, inv_sqrt_d
        )
        actual = torch.full_like(out, 77.0)
        dash_prefill_scores(
            idx_q=idx_q,
            k_bar=k_bar,
            block_table=block_table,
            req=req,
            keep=keep,
            out=actual,
            off=off,
            n=n,
            W=W,
            inv_sqrt_d=inv_sqrt_d,
            cu_seqlens_q_host=cu,
            context_lens_host=context_host,
            seq_lens_host=seq_host,
            block_size=block_size,
            local_blocks=local_blocks,
            impl=impl,
        )
        assert_accuracy(actual, reference)

    perf_data = generate_data(
        prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts, off, n
    )
    p_idx_q, p_k_bar, p_bt, p_req, p_keep, p_out, p_cu, p_ctx, p_seq = perf_data
    executor = make_executor(
        dash_prefill_scores,
        kwargs={
            "idx_q": p_idx_q,
            "k_bar": p_k_bar,
            "block_table": p_bt,
            "req": p_req,
            "keep": p_keep,
            "out": p_out,
            "off": off,
            "n": n,
            "W": W,
            "inv_sqrt_d": inv_sqrt_d,
            "cu_seqlens_q_host": p_cu,
            "context_lens_host": p_ctx,
            "seq_lens_host": p_seq,
            "block_size": block_size,
            "local_blocks": local_blocks,
        },
        impl=impl,
        impl_ref="independent_per_row_dot_reference",
        accuracy_checked=not skip_accuracy,
    )
    check_performance(executor, enable_perf=case in perf_shape)
