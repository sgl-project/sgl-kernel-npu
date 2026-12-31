# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.vision import FULL_ROWS, LOCAL_ROWS, generate_data

# TP4 packs three projections per local row and restores one context.
_SMALL_QKV = (3 * 388, 4, 256)
_SMALL_CONTEXT = (4, 388, 256)
_LARGE_QKV = (3 * LOCAL_ROWS, 4, 256)
_LARGE_CONTEXT = (4, LOCAL_ROWS, 256)
perf_shape = [_SMALL_QKV, _SMALL_CONTEXT, _LARGE_QKV, _LARGE_CONTEXT]


@pytest.mark.parametrize(
    "first, second, width",
    [
        pytest.param(*_SMALL_QKV, id="tp4-pack-qkv-388"),
        pytest.param(*_SMALL_CONTEXT, id="tp4-restore-context-388"),
        pytest.param(*_LARGE_QKV, id="tp4-pack-qkv-2148"),
        pytest.param(*_LARGE_CONTEXT, id="tp4-restore-context-2148"),
        pytest.param(
            8, 188, 128, marks=pytest.mark.extra_checks, id="eight-groups-width-128"
        ),
        pytest.param(
            FULL_ROWS,
            2,
            1024,
            marks=pytest.mark.extra_checks,
            id="full-grid-two-groups",
        ),
        pytest.param(1, 1, 64, id="edge-single-group"),
    ],
)
def test_transpose_groups(first, second, width):
    from sgl_kernel_npu.operators.data_move import transpose_groups

    x = generate_data(first * second, width).view(first, second, width)
    out = x.new_empty(second, first, width)
    executor = check_accuracy(
        transpose_groups, args=(x,), kwargs={"out": out}, mutable_kwargs=("out",)
    )
    check_performance(executor, enable_perf=x.shape in perf_shape)


@pytest.mark.extra_checks
def test_transpose_groups_into_grid():
    from sgl_kernel_npu.operators.data_move import transpose_groups

    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    impl, _ = get_test_impls()
    require_test_impl(transpose_groups, impl)
    # Context is restored directly into a rank's slice of the projection grid.
    for groups, rows in ((4, 64), (3, 65), (1, 127), (8, 65)):
        x = generate_data(groups * rows, 256).view(groups, rows, 256)
        grid = x.new_zeros(rows + 2, groups, 256)
        transpose_groups(x, out=grid[1:-1], impl=impl)
        torch.testing.assert_close(grid[1:-1], x.transpose(0, 1), atol=0, rtol=0)
        assert not grid[0].any() and not grid[-1].any()


@pytest.mark.extra_checks
def test_transpose_cannot_overwrite_input():
    from sgl_kernel_npu.operators.data_move import transpose_groups

    impl, _ = get_test_impls()
    x = generate_data(8, 64).view(2, 4, 64)
    with pytest.raises(ValueError, match="overlap"):
        transpose_groups(x, out=x.view(4, 2, 64), impl=impl)
