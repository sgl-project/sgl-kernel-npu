"""DASH prefill score geometry (torch_native only).

The geometry is computed once per prefill step and shared by every DASH layer.
The reference derives per-row request ids from ``cu_seqlens_q`` and builds the
keep mask directly from the request lengths.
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

perf_shape = [([32, 64], [2, 3], 8, 32, 1)]


def generate_data(prefix_lens, q_lens, W, block_size, local_blocks):
    cu = [0]
    for q_len in q_lens:
        cu.append(cu[-1] + q_len)
    req = torch.cat(
        [torch.full((q_len,), r, dtype=torch.int64) for r, q_len in enumerate(q_lens)]
    )
    cu_t = torch.tensor(cu, dtype=torch.int64)
    context_t = torch.tensor(prefix_lens, dtype=torch.int64)
    seq_t = torch.tensor(
        [prefix + q_len for prefix, q_len in zip(prefix_lens, q_lens)],
        dtype=torch.int64,
    )
    return req, cu_t, context_t, seq_t, W, block_size, local_blocks


def reference_geometry(prefix_lens, q_lens, W, block_size, local_blocks):
    req = []
    keep = []
    for r, q_len in enumerate(q_lens):
        seq_len = prefix_lens[r] + q_len
        for row in range(q_len):
            q_pos = prefix_lens[r] + row
            q_blk = q_pos // block_size
            req.append(r)
            keep.append(
                [
                    col <= q_blk - local_blocks and col * block_size < seq_len
                    for col in range(W)
                ]
            )
    return (
        torch.tensor(req, dtype=torch.int64, device="cpu"),
        torch.tensor(keep, dtype=torch.bool, device="cpu").reshape(len(req), W),
    )


@pytest.mark.parametrize(
    "prefix_lens,q_lens,W,block_size,local_blocks",
    [
        pytest.param(
            [32, 64],
            [2, 3],
            8,
            32,
            1,
            id="unlimited-ocr2-prefill-geometry-2reqs",
        ),
        pytest.param([0], [1], 2, 2, 0, id="edge-single-row"),
    ],
)
def test_dash_prefill_score_geometry(prefix_lens, q_lens, W, block_size, local_blocks):
    from sgl_kernel_npu.operators.attention import dash_prefill_score_geometry

    row2req, cu, context, seq, _, _, _ = generate_data(
        prefix_lens, q_lens, W, block_size, local_blocks
    )
    impl, _ = get_test_impls()
    require_test_impl(dash_prefill_score_geometry, impl)
    accuracy_checked = get_skip_acc_check() is not True
    if accuracy_checked:
        actual_req, actual_keep = dash_prefill_score_geometry(
            row2req=row2req,
            cu_seqlens_q=cu,
            context_lens=context,
            seq_lens=seq,
            W=W,
            block_size=block_size,
            local_blocks=local_blocks,
            impl=impl,
        )
        ref_req, ref_keep = reference_geometry(
            prefix_lens, q_lens, W, block_size, local_blocks
        )
        assert_accuracy(actual_req, ref_req.to(actual_req.device))
        assert_accuracy(actual_keep, ref_keep.to(actual_keep.device))

    case = (prefix_lens, q_lens, W, block_size, local_blocks)
    executor = make_executor(
        dash_prefill_score_geometry,
        kwargs={
            "row2req": row2req,
            "cu_seqlens_q": cu,
            "context_lens": context,
            "seq_lens": seq,
            "W": W,
            "block_size": block_size,
            "local_blocks": local_blocks,
        },
        impl=impl,
        impl_ref="independent_reference",
        accuracy_checked=accuracy_checked,
    )
    check_performance(executor, enable_perf=case in perf_shape)
