"""Synthetic three-stage draft commits using the V4 layout from SGLang PR 140."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance

perf_shape = [(8, 5120)]


def generate_data(shape, slot_dtype=torch.int64):
    rows, width = shape
    # Signed powers of two and sparse WKV rows keep exact byte comparisons
    # stable across GEMM accumulation orders while distinguishing all stages.
    device = torch.get_default_device()
    with torch.device("cpu"):
        torch.manual_seed(37)
        x = (torch.randint(0, 2, (rows, width)) * 2 - 1).bfloat16()
        weight = torch.zeros(1536, width)
        columns = torch.arange(1536)
        weight[columns, (columns * 7 + 1) % width] = 1
        scale = torch.full((1536, width // 64, 2), 127, dtype=torch.uint8)
        scale[512:1024] = 126
        scale[1024:] = 128
        gamma = torch.ones(3, 512, dtype=torch.bfloat16)
        gamma[1, :64] = 0
        gamma[2, 64:128] = 2**-25
        # This group places E4M3 values exactly on rounding ties at the scale floor.
        gamma[0, :64] = 336 * 2**-22
        # Stage 0 identity, stage 1 quarter-turn, stage 2 half-turn.
        cos = (
            torch.tensor([1, 0, -1], dtype=torch.bfloat16)[:, None, None]
            .expand(3, rows, 64)
            .contiguous()
        )
        sin = (
            torch.tensor([0, 1, 0], dtype=torch.bfloat16)[:, None, None]
            .expand(3, rows, 64)
            .contiguous()
        )
        if width == 5120:
            cos, sin = cos[1], sin[1]
        slots = torch.arange(rows, dtype=slot_dtype).flip(0)
        if rows > 1:
            slots[1] = -1
        if rows > 4:
            slots[4] = rows + 42
        caches = [
            torch.full((rows + 3, 608), 0x55, dtype=torch.uint8) for _ in range(3)
        ]
    return dict(
        x=x.to(device),
        weight=weight.to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .view(torch.float8_e4m3fn),
        weight_scale=scale.to(device),
        gamma=gamma.to(device),
        cos=cos.to(device),
        sin=sin.to(device),
        slots=slots.to(device),
        caches=[buf.to(device) for buf in caches],
    )


@pytest.mark.parametrize(
    "shape, slot_dtype",
    [
        pytest.param((8, 5120), torch.int64, id="dspark-b8-v41-flash-width"),
        pytest.param((5, 128), torch.int64, id="partial-tile-multiple-sink-rows"),
        pytest.param((5, 128), torch.int32, id="partial-tile-int32-slots"),
        pytest.param((1, 128), torch.int64, id="one-live-row"),
        pytest.param(
            (0, 128), torch.int64, id="empty-commit", marks=pytest.mark.extra_checks
        ),
    ],
)
def test_dspark_commit_kv(shape, slot_dtype):
    from sgl_kernel_npu.operators.speculative import dspark_commit_kv

    require_test_impl(dspark_commit_kv, get_test_impls()[0])
    kwargs = generate_data(shape, slot_dtype)
    executor = check_accuracy(
        dspark_commit_kv, kwargs=kwargs, mutable_kwargs=("caches",)
    )
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_reject_aliased_rings():
    from sgl_kernel_npu.operators.speculative import dspark_commit_kv

    require_test_impl(dspark_commit_kv, "auto")
    kwargs = generate_data((1, 128))
    kwargs["caches"][2] = kwargs["caches"][0]
    with pytest.raises(ValueError, match="distinct"):
        dspark_commit_kv(**kwargs)
