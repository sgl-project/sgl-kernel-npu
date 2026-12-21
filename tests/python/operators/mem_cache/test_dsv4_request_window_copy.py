"""Numerical and graph-replay checks for request-window row copy and commit."""

import pytest
import torch

pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.mem_cache import (
    commit_request_window_rows,
    copy_request_window_rows,
)
from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

EXACT_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0, rtol=0),
    "torch.uint8": AccuracyStandard(atol=0, rtol=0),
    "torch.int64": AccuracyStandard(atol=0, rtol=0),
}


def _make_buffer(rows: int, row_dim: int, dtype: torch.dtype, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype == torch.uint8:
        data = torch.randint(0, 256, (rows, row_dim), dtype=torch.uint8, generator=gen)
    else:
        data = torch.empty((rows, row_dim), dtype=dtype).normal_(
            mean=0.0, std=0.5, generator=gen
        )
    return data.to("npu")


def _capture(fn):
    warm = torch.npu.Stream()
    warm.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warm):
        for _ in range(3):
            fn()
    torch.npu.current_stream().wait_stream(warm)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fn()
    return graph


@pytest.mark.parametrize(
    "case",
    [
        # A3 BF16 row payload (576 * 2B = 1152B, 8B-aligned int64 copy path).
        pytest.param(
            dict(
                num_rows=256, row_dim=576, dtype=torch.bfloat16, idx_dtype=torch.int64
            ),
            id="a3-bf16-576",
        ),
        # A5 packed row payload (656B uint8/FP8, 8B-aligned int64 copy path).
        pytest.param(
            dict(num_rows=512, row_dim=656, dtype=torch.uint8, idx_dtype=torch.int32),
            id="a5-packed-656",
        ),
        # Non-8B-aligned width exercises the uint8 fallback path.
        pytest.param(
            dict(num_rows=64, row_dim=133, dtype=torch.uint8, idx_dtype=torch.int64),
            id="unaligned-133B",
        ),
        pytest.param(
            dict(num_rows=0, row_dim=576, dtype=torch.bfloat16, idx_dtype=torch.int64),
            id="empty",
        ),
        pytest.param(
            dict(
                num_rows=2048,
                row_dim=656,
                dtype=torch.uint8,
                idx_dtype=torch.int64,
                strided=True,
            ),
            id="perf-2048-strided",
        ),
    ],
)
def test_copy_request_window_rows(case):
    num_rows = case["num_rows"]
    row_dim = case["row_dim"]
    dtype = case["dtype"]
    idx_dtype = case["idx_dtype"]
    src_rows = max(num_rows + 64, 128)
    dst_rows = max(num_rows + 64, 128)
    src = _make_buffer(src_rows, row_dim, dtype, seed=11)
    dst_init = _make_buffer(dst_rows, row_dim, dtype, seed=22)

    perm = torch.randperm(dst_rows, device="npu")[:num_rows].to(idx_dtype)
    src_loc = (torch.arange(num_rows, device="npu") * 7 % src_rows).to(idx_dtype)
    dst_loc = perm
    if case.get("strided"):
        src_loc = torch.stack((src_loc, src_loc), dim=-1)[:, 0]
        dst_loc = torch.stack((dst_loc, dst_loc), dim=-1)[:, 0]

    impl, impl_ref = get_test_impls()
    check_acc = get_skip_acc_check() is not True
    if check_acc:
        require_distinct_impls(copy_request_window_rows, impl, impl_ref)
    else:
        require_test_impl(copy_request_window_rows, impl)

    if check_acc:
        actual = dst_init.clone()
        ref = dst_init.clone()
        copy_request_window_rows(src, ref, src_loc, dst_loc, impl=impl_ref)
        copy_request_window_rows(src, actual, src_loc, dst_loc, impl=impl)
        assert_accuracy(actual, ref, EXACT_STANDARD, path="dst")

    dst_perf = dst_init.clone()

    def executor():
        return copy_request_window_rows(src, dst_perf, src_loc, dst_loc, impl=impl)

    executor.func = copy_request_window_rows
    executor.impl = impl
    executor.impl_ref = impl_ref
    executor.accuracy_checked = check_acc
    check_performance(executor, enable_perf=num_rows == 2048)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(num_rows=128, row_dim=576, dtype=torch.bfloat16, skip_ratio=4),
            id="a3-bf16-masked",
        ),
        pytest.param(
            dict(num_rows=512, row_dim=656, dtype=torch.uint8, skip_ratio=0),
            id="a5-packed-656",
        ),
        pytest.param(
            dict(num_rows=32, row_dim=131, dtype=torch.uint8, skip_ratio=2),
            id="unaligned-131B",
        ),
        pytest.param(
            dict(num_rows=32, row_dim=656, dtype=torch.uint8, skip_ratio=1),
            id="all-skipped",
        ),
    ],
)
def test_commit_request_window_rows(case):
    num_rows = case["num_rows"]
    row_dim = case["row_dim"]
    dtype = case["dtype"]
    capacity = 256
    num_slots = max(4, (num_rows + 31) // 32)
    ws_rows = num_rows + 32
    state_rows = num_slots * capacity + 16

    workspace = _make_buffer(ws_rows, row_dim, dtype, seed=31)
    state_init = _make_buffer(state_rows, row_dim, dtype, seed=41)
    tags_init = torch.full((state_rows,), -1, dtype=torch.int64, device="npu")

    write_loc = torch.arange(num_rows, dtype=torch.int32, device="npu") + 4
    req = (torch.arange(num_rows, dtype=torch.int64, device="npu") // 32) % num_slots
    pos = torch.arange(num_rows, dtype=torch.int64, device="npu") + 100
    skip_ratio = case["skip_ratio"]
    if skip_ratio == 0:
        commit_mask = torch.ones(num_rows, dtype=torch.bool, device="npu")
    elif skip_ratio == 1:
        commit_mask = torch.zeros(num_rows, dtype=torch.bool, device="npu")
    else:
        commit_mask = (torch.arange(num_rows, device="npu") % skip_ratio) != 0

    impl, impl_ref = get_test_impls()
    check_acc = get_skip_acc_check() is not True
    if check_acc:
        require_distinct_impls(commit_request_window_rows, impl, impl_ref)
    else:
        require_test_impl(commit_request_window_rows, impl)

    if check_acc:
        actual_state, actual_tags = state_init.clone(), tags_init.clone()
        ref_state, ref_tags = state_init.clone(), tags_init.clone()
        commit_request_window_rows(
            workspace,
            ref_state,
            ref_tags,
            write_loc,
            req,
            pos,
            commit_mask,
            capacity=capacity,
            impl=impl_ref,
        )
        commit_request_window_rows(
            workspace,
            actual_state,
            actual_tags,
            write_loc,
            req,
            pos,
            commit_mask,
            capacity=capacity,
            impl=impl,
        )
        assert_accuracy(actual_state, ref_state, EXACT_STANDARD, path="state")
        assert_accuracy(actual_tags, ref_tags, EXACT_STANDARD, path="tags")

    state_perf, tags_perf = state_init.clone(), tags_init.clone()

    def executor():
        return commit_request_window_rows(
            workspace,
            state_perf,
            tags_perf,
            write_loc,
            req,
            pos,
            commit_mask,
            capacity=capacity,
            impl=impl,
        )

    executor.func = commit_request_window_rows
    executor.impl = impl
    executor.impl_ref = impl_ref
    executor.accuracy_checked = check_acc
    check_performance(executor, enable_perf=num_rows == 512)


def test_commit_request_window_rows_graph_replay():
    capacity = 64
    workspace = _make_buffer(64, 656, torch.uint8, seed=51)
    state = _make_buffer(4 * capacity + 16, 656, torch.uint8, seed=61)
    tags = torch.full((4 * capacity + 16,), -1, dtype=torch.int64, device="npu")
    write_loc = torch.arange(32, dtype=torch.int32, device="npu")
    req = torch.arange(32, dtype=torch.int64, device="npu") // 8
    pos = torch.arange(32, dtype=torch.int64, device="npu") + 50
    commit_mask = (torch.arange(32, device="npu") % 3) != 0

    graph = _capture(
        lambda: commit_request_window_rows(
            workspace,
            state,
            tags,
            write_loc,
            req,
            pos,
            commit_mask,
            capacity=capacity,
            impl="triton",
        )
    )
    pos.add_(20)
    commit_mask.logical_not_()
    ref_state, ref_tags = state.clone(), tags.clone()
    graph.replay()
    torch.npu.synchronize()

    commit_request_window_rows(
        workspace,
        ref_state,
        ref_tags,
        write_loc,
        req,
        pos,
        commit_mask,
        capacity=capacity,
        impl="torch_native",
    )
    assert_accuracy(state, ref_state, EXACT_STANDARD, path="state")
    assert_accuracy(tags, ref_tags, EXACT_STANDARD, path="tags")


@pytest.mark.extra_checks
def test_copy_commit_validation():
    src = torch.empty((8, 64), dtype=torch.bfloat16, device="npu")
    dst = torch.empty((8, 32), dtype=torch.bfloat16, device="npu")
    idx = torch.arange(4, dtype=torch.int64, device="npu")
    with pytest.raises(ValueError, match="byte widths must match"):
        copy_request_window_rows(src, dst, idx, idx)
