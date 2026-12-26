"""Check that padding writes never touch live attention rows."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(8, 64, 512), (128, 64, 512)]


def generate_data(shape, dtype, status_dtype):
    output = torch.randn(shape, dtype=dtype)
    slots = torch.arange(shape[0], dtype=torch.int64) % 5 + 62
    if status_dtype == torch.bool:
        return dict(output=output, row_status=slots >= 64)
    return dict(output=output, row_status=slots.to(status_dtype), min_valid_slot=64)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((8, 64, 512), id="decode"),
        pytest.param((128, 64, 512), id="verify"),
        pytest.param((1, 64, 512), id="single"),
        pytest.param((47, 33, 127), id="tail"),
        pytest.param((5, 1, 16), id="narrow"),
        pytest.param((0, 64, 512), id="empty"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("status_dtype", [torch.bool, torch.int32, torch.int64])
def test_zero_invalid_attention_rows(shape, dtype, status_dtype):
    from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

    executor = check_accuracy(
        zero_invalid_attention_rows_,
        kwargs=generate_data(shape, dtype, status_dtype),
        mutable_kwargs=("output",),
        standard={str(dtype): AccuracyStandard(0, 0)},
    )
    check_performance(
        executor,
        enable_perf=shape in perf_shape
        and dtype == torch.bfloat16
        and status_dtype == torch.int64,
    )


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_slot_threshold_and_live_mask(impl):
    from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

    data = torch.full((6, 2, 128), -1, dtype=torch.bfloat16)
    slots = torch.tensor([-1, 0, 63, 64, 65, 2**33], dtype=torch.int64)
    data[:3].fill_(float("nan"))
    assert (
        zero_invalid_attention_rows_(data, slots, min_valid_slot=64, impl=impl) is None
    )
    assert (data[:3] == 0).all() and (data[3:] == -1).all()
    data.fill_(2)
    zero_invalid_attention_rows_(data, slots < 64, impl=impl)
    assert (data[:3] == 2).all() and (data[3:] == 0).all()


def test_reject_ambiguous_status_and_incompatible_shapes():
    from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

    data = torch.zeros((5, 2, 128), dtype=torch.bfloat16)
    mask = torch.ones(5, dtype=torch.bool)
    with pytest.raises(ValueError, match="min_valid_slot"):
        zero_invalid_attention_rows_(data, mask, min_valid_slot=1)
    with pytest.raises(ValueError, match="min_valid_slot"):
        zero_invalid_attention_rows_(data, mask.int())
    with pytest.raises(ValueError, match="min_valid_slot"):
        zero_invalid_attention_rows_(data, mask.int(), min_valid_slot=-1)
    with pytest.raises(ValueError, match="row_status"):
        zero_invalid_attention_rows_(data, mask[:-1])
    with pytest.raises(ValueError, match="output"):
        zero_invalid_attention_rows_(data.transpose(1, 2), mask)
    with pytest.raises(TypeError, match="output"):
        zero_invalid_attention_rows_(data.float(), mask)
    with pytest.raises(TypeError, match="row_status"):
        zero_invalid_attention_rows_(data, mask.float())


@pytest.mark.extra_checks
@pytest.mark.parametrize("status_dtype", [torch.bool, torch.int64])
def test_replay_refreshes_status(status_dtype):
    from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

    data = generate_data((17, 64, 512), torch.bfloat16, status_dtype)
    for warmup in range(3):
        zero_invalid_attention_rows_(**data)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        zero_invalid_attention_rows_(**data)
    for live_count in (17, 0, 8, 1):
        live = torch.arange(17) < live_count
        data["row_status"].copy_(
            live if status_dtype == torch.bool else live.long() + 63
        )
        data["output"].fill_(3)
        graph.replay()
        torch.npu.synchronize()
        expected = torch.full_like(data["output"], 3)
        expected[live_count:].zero_()
        torch.testing.assert_close(data["output"], expected, rtol=0, atol=0)
