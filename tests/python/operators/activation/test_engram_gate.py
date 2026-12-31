"""Engram per-copy gating, projected queries and image bypass."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(8, 4, 5120), (128, 4, 5120)]


def generate_data(shape, dtype, projected, images):
    tokens, copies, width = shape
    data = dict(
        residual=torch.randn(shape, dtype=torch.bfloat16),
        key_value=torch.randn(tokens, (copies + 1) * width, dtype=torch.bfloat16),
        query_weight=torch.randn(copies, width, dtype=dtype),
        key_weight=torch.randn(copies, width, dtype=dtype),
        eps=1e-6,
        clamp_value=1e-6,
    )
    if projected:
        data["query"] = data["residual"].float().roll(7, dims=-1)
    if images:
        data["input_ids"] = torch.arange(tokens, dtype=torch.int64) % 5
        data["image_token_id"] = 1
    return data


@pytest.mark.parametrize(
    "shape, projected, images",
    [
        pytest.param((8, 4, 5120), False, True, id="decode"),
        pytest.param((128, 4, 5120), False, True, id="verify"),
        pytest.param((3, 4, 5120), True, True, id="projected-images"),
        pytest.param((1, 4, 4096), False, False, id="single"),
        pytest.param((0, 4, 5120), False, False, id="empty"),
        pytest.param((7, 2, 1024), True, False, id="two-copies"),
        pytest.param((5, 1, 8192), False, True, id="wide"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_engram_gate(shape, projected, images, dtype):
    from sgl_kernel_npu.operators.activation import engram_gate

    executor = check_accuracy(
        engram_gate,
        kwargs=generate_data(shape, dtype, projected, images),
        standard={"torch.bfloat16": AccuracyStandard(0.008, 0.008)},
    )
    check_performance(
        executor, enable_perf=shape in perf_shape and dtype == torch.float32
    )


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_only_query_is_projected_and_image_ids_are_not_narrowed(impl):
    from sgl_kernel_npu.operators.activation import engram_gate

    data = generate_data((2, 2, 1024), torch.float32, True, True)
    data["residual"].zero_()
    data["query"][:, 0].fill_(1)
    data["query"][:, 1].fill_(-2)
    data["key_value"].fill_(1)
    data["query_weight"].fill_(1 / 32)
    data["key_weight"].fill_(1)
    data["input_ids"][0] = 2**32 + 1
    output = engram_gate(**data, impl=impl)
    expected = torch.sigmoid(torch.tensor([1.0, -1.0])).to(torch.bfloat16)
    torch.testing.assert_close(
        output[0], expected[:, None].expand(2, 1024), rtol=0, atol=0
    )
    torch.testing.assert_close(output[1], data["residual"][1], rtol=0, atol=0)
    assert not data["residual"].count_nonzero().item()


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_cancellation_uses_clamped_magnitude(impl):
    from sgl_kernel_npu.operators.activation import engram_gate

    data = generate_data((1, 2, 5120), torch.float32, True, False)
    data["residual"].zero_()
    data["query"].fill_(1)
    data["query"][:, :, 1::2] = -1
    data["key_value"].fill_(1)
    data["query_weight"].fill_(1)
    data["key_weight"].fill_(1)
    data["clamp_value"] = 1.0
    output = engram_gate(**data, impl=impl)
    expected = torch.sigmoid(torch.ones_like(output, dtype=torch.float32)).to(
        output.dtype
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_zero_score_sign_at_zero_inverse_rms(impl):
    """Large finite queries yield an infinite square sum but a finite dot numerator."""
    from sgl_kernel_npu.operators.activation import engram_gate
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    data = generate_data((2, 4, 5120), torch.float32, True, False)
    data["residual"].zero_()
    data["query"][0].fill_(1e20)
    data["query"][1].fill_(-1e20)
    data["key_value"].fill_(1)
    data["query_weight"].fill_(1)
    data["key_weight"].fill_(1)
    data["clamp_value"] = 1.0
    output = engram_gate(**data, impl=impl)
    negative_root = 1.0 if get_hardware().generation == Generation.ARCH35 else -1.0
    expected = torch.tensor([1.0, negative_root]).sigmoid().to(output.dtype)
    torch.testing.assert_close(
        output, expected[:, None, None].expand_as(output), rtol=0, atol=0
    )


def test_engram_gate_validation():
    from sgl_kernel_npu.operators.activation import engram_gate

    data = generate_data((3, 4, 1024), torch.float32, False, False)
    with pytest.raises(ValueError, match="key_value"):
        engram_gate(**dict(data, key_value=data["key_value"][:, :-1]))
    with pytest.raises(ValueError, match="query"):
        engram_gate(**data, query=data["residual"])
    with pytest.raises(ValueError, match="image_token_id"):
        engram_gate(**data, input_ids=torch.arange(3))
    with pytest.raises(ValueError, match="eps"):
        engram_gate(**dict(data, eps=0.0))
    with pytest.raises(ValueError, match="clamp_value"):
        engram_gate(**dict(data, clamp_value=-1.0))
    with pytest.raises(TypeError, match="bfloat16"):
        engram_gate(**dict(data, residual=data["residual"].float()))
    with pytest.raises(ValueError, match="contiguous"):
        engram_gate(
            **dict(data, query_weight=data["query_weight"].t().contiguous().t())
        )


@pytest.mark.extra_checks
@pytest.mark.parametrize("projected", [True, False])
def test_replay_changes_gate_and_bypass(projected):
    from sgl_kernel_npu.operators.activation import engram_gate

    data = generate_data((8, 4, 5120), torch.float32, projected, True)
    for warmup in range(3):
        engram_gate(**data)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = engram_gate(**data)
    for step in range(4):
        data["input_ids"].zero_()
        data["input_ids"][step] = 1
        data["key_value"].neg_()
        data["residual"].add_(0.25)
        if projected:
            data["query"].neg_()
        graph.replay()
        torch.npu.synchronize()
        expected = engram_gate(**data, impl="torch_native")
        torch.testing.assert_close(output[step], data["residual"][step], rtol=0, atol=0)
        torch.testing.assert_close(output, expected, rtol=0.008, atol=0.008)
