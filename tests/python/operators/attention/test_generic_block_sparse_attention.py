"""Qwen paged GBSA and its schedule, checked against independent attention."""

import pytest
import torch
from sgl_kernel_npu.operators.attention import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from sgl_kernel_npu.operators.utils.cann import detect_cann_version

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, make_executor, require_test_impl
from tests.python.utils.performance import check_performance

# Qwen has 24 Q heads and 2 KV heads. Attention TP8 leaves 3 Q heads and 1 KV head.
perf_shapes = [(32, 1), (32, 4), (2, 16)]  # (requests, queries per request)


@pytest.fixture(scope="module", autouse=True)
def require_gbsa():
    version = detect_cann_version()
    if version not in ("9.2.0", "9.3.0"):
        pytest.skip(f"GBSA requires CANN 9.2.0 or 9.3.0 (found {version})")


def generate_data(batch, width, prefix, per_query, residual):
    """Interleave physical pages so consecutive logical pages need a table lookup."""
    torch.npu.manual_seed(42)
    page_size, topk, block_size = 128, 512, 4
    rows = batch * width
    pages_per_seq = (prefix + width + page_size - 1) // page_size
    pages = torch.arange(batch * pages_per_seq, dtype=torch.int32)
    table = pages.view(pages_per_seq, batch).T.contiguous()
    q = torch.randn(rows, 3, 256, dtype=torch.bfloat16)
    k = torch.randn(pages.numel(), page_size, 1, 256, dtype=q.dtype)
    v = torch.randn_like(k)

    visible = torch.arange(1, width + 1, dtype=torch.int32).repeat(batch) + prefix
    segment = 1 if per_query else width
    if per_query:
        # Verify shares KV pages across four queries with different visible lengths.
        table = table.repeat_interleave(width, dim=0)
    cu_q = torch.arange(0, rows + 1, segment, dtype=torch.int64)
    lengths = visible[segment - 1 :: segment].contiguous()

    # Give the newest tokens high scores. Missing a tail token would otherwise
    # barely change the average over more than 2,000 random values.
    last = visible.long() - 1
    page = table[torch.arange(rows) // segment, last // page_size].long()
    q[..., 0] = q.size(-1) ** 0.5
    k[page, last % page_size, 0, 0] = 10

    # Keep up to 511 old blocks and the newest one. In mode 1 the kernel
    # supplies any partial tail, so only complete blocks belong in the list.
    blocks = (visible if residual else visible + block_size - 1) // block_size
    counts = blocks.clamp_max(topk)
    slots = torch.arange(topk, dtype=torch.int32)
    ids = torch.where(slots < counts[:, None], slots, -1)
    ids[:, -1] = torch.where(blocks >= topk, blocks - 1, -1)
    options = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=lengths,
        softmax_precision=0,
        residual_block_mode=residual,
    )
    return q, k, v, ids[None], counts[None], [1, block_size], table, options


@pytest.mark.parametrize(
    "batch,width,prefix,per_query,residual,return_lse",
    [
        pytest.param(
            32, 1, 4098, True, 1, False, id="qwen3-8-flash-next-decode-b32-tail3"
        ),
        pytest.param(
            32,
            4,
            4094,
            True,
            1,
            False,
            id="qwen3-8-flash-next-verify-b32-w4-cross-page",
        ),
        pytest.param(
            2, 16, 24576, False, 1, False, id="qwen3-8-flash-next-prefill-b2-prefix24k"
        ),
        pytest.param(
            1,
            1,
            130,
            False,
            0,
            True,
            id="edge-explicit-partial-block-lse",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_generic_block_sparse_attention(
    batch, width, prefix, per_query, residual, return_lse
):
    impl, _ = get_test_impls()
    require_test_impl(generic_block_sparse_attention_metadata, impl)
    q, k, v, ids, counts, shape, table, options = generate_data(
        batch, width, prefix, per_query, residual
    )
    schedule = make_executor(
        generic_block_sparse_attention_metadata,
        args=(ids, counts, q.size(1), k.size(2), q.size(2), shape),
        kwargs=dict(
            max_seqlen_q=1 if per_query else width,
            max_seqlen_kv=table.size(1) * k.size(1),
            **options,
        ),
    )
    metadata = schedule()
    assert metadata.shape == (1024,) and metadata.dtype == torch.int32
    assert metadata.device == q.device
    executor = check_accuracy(
        generic_block_sparse_attention,
        args=(q, k, v, ids, counts, shape),
        kwargs=dict(
            metadata=metadata,
            block_table=table,
            softmax_scale=q.size(-1) ** -0.5,
            return_softmax_lse=return_lse,
            **options,
        ),
    )
    # A schedule is opaque. Check its effect through the attention result.
    schedule.accuracy_checked = executor.accuracy_checked
    enable_perf = (batch, width) in perf_shapes
    check_performance(schedule, enable_perf=enable_perf)
    check_performance(executor, enable_perf=enable_perf)
