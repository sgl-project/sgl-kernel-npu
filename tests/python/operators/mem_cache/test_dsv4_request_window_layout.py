"""Numerical and graph-replay checks for build_request_window_layout."""

import pytest
import torch

pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.mem_cache import build_request_window_layout
from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance


def _first_row_offsets(req: torch.Tensor):
    n = req.numel()
    offset = torch.arange(n, dtype=torch.int64, device=req.device)
    starts = torch.ones(n, dtype=torch.bool, device=req.device)
    starts[1:] = req[1:] != req[:-1]
    group = starts.cumsum(0) - 1
    first = torch.cummax(torch.where(starts, offset, 0), dim=0).values
    ends = torch.ones(n, dtype=torch.bool, device=req.device)
    ends[:-1] = starts[1:]
    last = torch.cummin(torch.where(ends, offset, n - 1).flip(0), dim=0).values.flip(0)
    return group, first, last


def _make_inputs(
    *,
    counts,
    starts,
    window=128,
    capacity=256,
    with_floor=False,
    num_groups=None,
    padded_rows=None,
    strided=False,
):
    device = torch.device("npu")
    req_parts, pos_parts, floor_parts = [], [], []
    for idx, (count, start) in enumerate(zip(counts, starts)):
        slot = (idx * 3 + 1) if idx % 5 != 4 else -1
        req_parts.append(torch.full((count,), slot, dtype=torch.int64, device=device))
        pos_parts.append(
            torch.arange(start, start + count, dtype=torch.int64, device=device)
        )
        if with_floor:
            floor_val = max(0, start - window // 2)
            floor_parts.append(
                torch.full((count,), floor_val, dtype=torch.int64, device=device)
            )
    req = torch.cat(req_parts)
    pos = torch.cat(pos_parts)
    floor = torch.cat(floor_parts) if with_floor else None
    if strided:
        req = torch.stack((req, req + 7), dim=-1)[:, 0]
        pos = torch.stack((pos, pos + 11), dim=-1)[:, 0]
        if floor is not None:
            floor = torch.stack((floor, floor + 13), dim=-1)[:, 0]
    group, first, last = _first_row_offsets(req)
    return dict(
        req=req,
        pos=pos,
        group=group,
        first=first,
        last=last,
        zero_row=64 * capacity,
        window=window,
        capacity=capacity,
        floor=floor,
        num_groups=num_groups,
        padded_rows=padded_rows,
    )


def _capture(fn):
    warm = torch.npu.Stream()
    warm.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warm):
        for _ in range(3):
            fn()
    torch.npu.current_stream().wait_stream(warm)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fn()
    return graph, out


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(counts=[1], starts=[0], num_groups=1), id="single-start0"),
        pytest.param(
            dict(counts=[4, 4, 4, 4], starts=[0, 20, 128, 512], num_groups=4),
            id="verify-4x4",
        ),
        pytest.param(
            dict(
                counts=[16, 300, 5],
                starts=[10, 400, 130],
                with_floor=True,
                num_groups=8,
                padded_rows=512,
            ),
            id="prefill-floor-padded",
        ),
        pytest.param(
            dict(
                counts=[3, 7, 11],
                starts=[5, 200, 600],
                window=64,
                capacity=128,
                with_floor=True,
                num_groups=4,
                strided=True,
            ),
            id="strided-inputs",
        ),
        pytest.param(
            dict(
                counts=[32] * 32,
                starts=[i * 17 for i in range(32)],
                num_groups=32,
                padded_rows=1024,
            ),
            id="extend-1024",
        ),
    ],
)
def test_build_request_window_layout(case):
    inputs = _make_inputs(**case)
    impl, impl_ref = get_test_impls()
    check_acc = get_skip_acc_check() is not True
    if check_acc:
        require_distinct_impls(build_request_window_layout, impl, impl_ref)
    else:
        require_test_impl(build_request_window_layout, impl)

    actual = build_request_window_layout(**inputs, impl=impl)
    if check_acc:
        ref = build_request_window_layout(**inputs, impl=impl_ref)
        assert actual["size"] == ref["size"]
        for key, expected in ref.items():
            if key == "size":
                continue
            assert_accuracy(actual[key], expected, path=key)

    def executor():
        return build_request_window_layout(**inputs, impl=impl)

    executor.func = build_request_window_layout
    executor.impl = impl
    executor.impl_ref = impl_ref
    executor.accuracy_checked = check_acc
    check_performance(executor, enable_perf=case.get("padded_rows") == 1024)


def test_build_request_window_layout_graph_replay():
    inputs = _make_inputs(
        counts=[4, 4, 4, 4],
        starts=[16, 140, 300, 512],
        with_floor=True,
        num_groups=4,
        padded_rows=16,
    )
    graph, out = _capture(lambda: build_request_window_layout(**inputs, impl="triton"))
    inputs["pos"].add_(3)
    inputs["floor"].add_(2)
    graph.replay()
    torch.npu.synchronize()

    ref = build_request_window_layout(**inputs, impl="torch_native")
    for key, expected in ref.items():
        if key == "size":
            assert out[key] == expected
        else:
            assert_accuracy(out[key], expected, path=key)


@pytest.mark.extra_checks
def test_build_request_window_layout_validation():
    empty = torch.empty(0, dtype=torch.int64, device="npu")
    with pytest.raises(ValueError, match="at least one query"):
        build_request_window_layout(empty, empty, empty, empty, empty, zero_row=0)
