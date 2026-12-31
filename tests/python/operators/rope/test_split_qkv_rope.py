# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.vision import (
    FULL_ROWS,
    HIDDEN_SIZE,
    LOCAL_ROWS,
    SMALL_ROWS,
    generate_data,
)

pytestmark = pytest.mark.parametrize(
    "head_first", [False, True], ids=["token-first", "head-first"]
)

perf_shape = [(FULL_ROWS, HIDDEN_SIZE), (FULL_ROWS - LOCAL_ROWS, HIDDEN_SIZE)]


@pytest.mark.parametrize(
    "tokens, heads, dim, parts, expanded",
    [
        pytest.param(1, 1, 64, 2, False, id="kv-single-token"),
        pytest.param(
            7, 8, 64, 3, True, marks=pytest.mark.extra_checks, id="qkv-expanded-table"
        ),
        pytest.param(
            67, 16, 64, 2, True, marks=pytest.mark.extra_checks, id="kv-expanded-table"
        ),
        # Head-parallel replay keeps the sequence and partitions 16 heads.
        pytest.param(
            SMALL_ROWS,
            2,
            64,
            3,
            False,
            marks=pytest.mark.extra_checks,
            id="qkv-small-tp8",
        ),
        pytest.param(
            SMALL_ROWS,
            4,
            64,
            3,
            False,
            marks=pytest.mark.extra_checks,
            id="qkv-small-tp4",
        ),
        pytest.param(
            SMALL_ROWS,
            16,
            64,
            3,
            False,
            marks=pytest.mark.extra_checks,
            id="qkv-image-574x424",
        ),
        pytest.param(
            LOCAL_ROWS,
            16,
            64,
            3,
            False,
            marks=pytest.mark.extra_checks,
            id="qkv-tp4-local-2148",
        ),
        pytest.param(FULL_ROWS, 16, 64, 3, False, id="qkv-image-2400x1700"),
        pytest.param(FULL_ROWS - LOCAL_ROWS, 16, 64, 2, False, id="kv-tp4-remote-6432"),
    ],
)
def test_split_qkv_rope(tokens, heads, dim, parts, expanded, head_first):
    from sgl_kernel_npu.operators.rope import split_qkv_rope

    width = heads * dim
    projection = generate_data(tokens, parts * width)
    angle = torch.randn(tokens, dim // 2, dtype=torch.float32)
    if expanded:
        # The second half is ignored, even if it differs from the first.
        angle = torch.cat((angle, torch.zeros_like(angle)), dim=-1)
    shape = (heads, tokens, dim) if head_first else (tokens, heads, dim)
    # Start each output inside a larger buffer, as for a remote KV slice.
    out = tuple(
        projection.new_empty(shape[0] + 1, *shape[1:])[1:] for _ in range(parts)
    )
    executor = check_accuracy(
        split_qkv_rope,
        args=(projection, angle.cos(), angle.sin()),
        kwargs={"out": out, "head_first": head_first},
        mutable_kwargs=("out",),
    )
    check_performance(executor, enable_perf=(tokens, width) in perf_shape)


@pytest.mark.extra_checks
def test_rotary_reuses_kernel_across_offsets(head_first):
    from sgl_kernel_npu.operators.rope import split_qkv_rope

    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(split_qkv_rope, impl, impl_ref)

    tokens, heads, dim = 17, 4, 64
    projection = generate_data(tokens, 3 * heads * dim)
    angles = torch.randn(tokens, dim // 2, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    shape = (tokens, heads, dim)
    expected = tuple(projection.new_empty(shape) for _ in range(3))
    split_qkv_rope(projection, cos, sin, out=expected, impl=impl_ref)

    if head_first:
        shape = (heads, tokens, dim)
        expected = tuple(t.transpose(0, 1) for t in expected)

    # Change only the storage offset. A rotation must never write the guard
    # elements on either side of a contiguous destination.
    size = tokens * heads * dim
    storage = projection.new_empty(3, size + 2)
    for offset in (0, 1):
        storage.fill_(-1)
        out = tuple(row[offset : offset + size].view(shape) for row in storage)
        split_qkv_rope(projection, cos, sin, out=out, head_first=head_first, impl=impl)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        assert (storage[:, :offset] == -1).all()
        assert (storage[:, offset + size :] == -1).all()


@pytest.mark.extra_checks
def test_invalid_layouts(head_first):
    from sgl_kernel_npu.operators.rope import split_qkv_rope

    impl, _ = get_test_impls()
    x = generate_data(7, 64)
    with pytest.raises(ValueError, match="projection"):
        split_qkv_rope(
            x,
            x.float(),
            x.float(),
            out=(x[:, None], x[:, None]),
            head_first=head_first,
            impl=impl,
        )

    # All views are contiguous and correctly shaped. The first aliases the
    # projection, the second case aliases two destinations by just one row.
    projection = generate_data(7, 3 * 64)
    table = x.float()
    shape = (1, 7, 64) if head_first else (7, 1, 64)
    q, k, v = x.new_empty(3, *shape)
    with pytest.raises(ValueError, match="overlap"):
        split_qkv_rope(
            projection,
            table,
            table,
            out=(projection.flatten()[: x.numel()].view(shape), k, v),
            head_first=head_first,
            impl=impl,
        )
    rows = x.new_empty(13, 1, 64)
    with pytest.raises(ValueError, match="overlap"):
        split_qkv_rope(
            projection,
            table,
            table,
            out=(q, rows[:7].view(shape), rows[6:].view(shape)),
            head_first=head_first,
            impl=impl,
        )
