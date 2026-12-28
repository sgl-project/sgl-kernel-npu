"""DASH prefill block scores (torch fallback only).

Production case uses Unlimited-OCR-2's index width (128), block size 32 and two
requests; the edge case uses a minimal single row and no host length lists.
The reference computes the same per-request matmul independently and apply the
keep mask in place.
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

perf_shape = [([32, 64], [2, 2], 128, 8, 32, 1, True)]


def generate_data(prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts):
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
    out = torch.empty(total_q, W, dtype=torch.float32)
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
        seq_t,
    )


def _reference_scores(
    idx_q,
    k_bar,
    block_table,
    req,
    keep,
    out,
    cu,
    context_lens_host,
    seq_lens_host,
    W,
    inv_sqrt_d,
    block_size,
    local_blocks,
):
    out_ref = torch.empty_like(out)
    n = out.shape[0]
    off = 0
    for r in range(len(cu) - 1):
        lo = max(off, cu[r])
        hi = min(off + n, cu[r + 1])
        if hi <= lo:
            continue
        w_r = W
        if context_lens_host is not None and seq_lens_host is not None:
            q_last = context_lens_host[r] + hi - 1 - cu[r]
            remote_hi = min(
                W - 1,
                (seq_lens_host[r] - 1) // block_size,
                q_last // block_size - local_blocks,
            )
            w_r = max(0, remote_hi + 1)
        if w_r > 0:
            pages = block_table[r, :w_r].to(torch.int64)
            kb = k_bar.index_select(0, pages)
            s = torch.matmul(idx_q[lo:hi].float(), kb.t()) * inv_sqrt_d
            s.clamp_(min=-1.0e4, max=1.0e4)
            out_ref[lo - off : hi - off, :w_r].copy_(s)
    out_ref.masked_fill_(~keep[off : off + n], -1.0e9)
    return out_ref


@pytest.mark.parametrize(
    "prefix_lens,q_lens,dim,W,block_size,local_blocks,with_hosts",
    [
        pytest.param(
            [32, 64],
            [2, 2],
            128,
            8,
            32,
            1,
            True,
            id="unlimited-ocr2-prefill-scores-2reqs-d128",
        ),
        pytest.param([0], [1], 8, 4, 2, 0, False, id="edge-single-row-d8"),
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
):
    from sgl_kernel_npu.operators.attention import dash_prefill_scores

    case = (prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts)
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
        _seq_t,
    ) = generate_data(prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts)
    inv_sqrt_d = dim**-0.5
    impl, _ = get_test_impls()
    require_test_impl(dash_prefill_scores, impl)
    skip_accuracy = bool(get_skip_acc_check())
    if not skip_accuracy:
        reference = _reference_scores(
            idx_q,
            k_bar,
            block_table,
            req,
            keep,
            out,
            cu,
            context_host,
            seq_host,
            W,
            inv_sqrt_d,
            block_size,
            local_blocks,
        )
        actual = torch.empty_like(out)
        dash_prefill_scores(
            idx_q=idx_q,
            k_bar=k_bar,
            block_table=block_table,
            req=req,
            keep=keep,
            out=actual,
            off=0,
            n=out.shape[0],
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
        prefix_lens, q_lens, dim, W, block_size, local_blocks, with_hosts
    )
    idx_q, k_bar, block_table, req, keep, out, cu, context_host, seq_host, _ = perf_data
    executor = make_executor(
        dash_prefill_scores,
        kwargs={
            "idx_q": idx_q,
            "k_bar": k_bar,
            "block_table": block_table,
            "req": req,
            "keep": keep,
            "out": out,
            "off": 0,
            "n": out.shape[0],
            "W": W,
            "inv_sqrt_d": inv_sqrt_d,
            "cu_seqlens_q_host": cu,
            "context_lens_host": context_host,
            "seq_lens_host": seq_host,
            "block_size": block_size,
            "local_blocks": local_blocks,
        },
        impl=impl,
        impl_ref=impl,
        accuracy_checked=not skip_accuracy,
    )
    check_performance(executor, enable_perf=case in perf_shape)
