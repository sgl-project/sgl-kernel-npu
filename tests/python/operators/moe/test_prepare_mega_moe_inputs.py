"""MegaMoE route sanitization, empty ranks and activation padding."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(128, 4096, 6, 128), (128, 4096, 6, 256), (128, 4096, 6, None)]


def generate_data(shape, strided=False):
    tokens, hidden, top_k, capacity = shape
    extra = 8 if strided else 0
    states = torch.randn(tokens, hidden + extra, dtype=torch.bfloat16)[:, :hidden]
    indices = torch.arange(tokens * (top_k + extra), dtype=torch.int32)
    indices = (indices % 384).reshape(tokens, top_k + extra)[:, :top_k]
    weights = torch.randn(tokens, top_k + extra)[:, :top_k]
    if tokens:
        indices[::5, -1] = -1
        weights[1::5] = 0
        weights[2::5, 0] = 0
    return dict(
        hidden_states=states, topk_ids=indices, topk_weights=weights, capacity=capacity
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((128, 4096, 6, 128), id="route-only"),
        pytest.param((128, 4096, 6, 256), id="pad-activations"),
        pytest.param((128, 4096, 6, None), id="local-rows"),
        pytest.param((0, 128, 6, None), id="empty-local"),
        pytest.param((0, 128, 6, 8), id="empty-capacity"),
        pytest.param((1, 128, 1, 1), id="single"),
        pytest.param((7, 127, 16, 13), id="partial-tail"),
        pytest.param((11, 1536, 8, None), id="local-tail"),
        pytest.param((257, 7168, 6, 512), id="wide"),
    ],
)
@pytest.mark.parametrize("strided", [False, True])
def test_prepare_mega_moe_inputs(shape, strided):
    from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

    data = generate_data(shape, strided)
    executor = check_accuracy(
        prepare_mega_moe_inputs,
        kwargs=data,
        standard={
            "torch.bfloat16": AccuracyStandard(0, 0),
            "torch.float32": AccuracyStandard(0, 0),
        },
    )
    check_performance(executor, enable_perf=shape in perf_shape and not strided)


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize("capacity", [None, 3, 5])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_activity_and_weight_scale(impl, capacity, dtype):
    from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

    states = torch.ones(3, 128, dtype=torch.bfloat16)
    ids = torch.tensor([[4, 7], [3, -1], [9, 9]], dtype=torch.int64)
    weights = torch.tensor([[0, 0.5], [1, 1], [0, 0]], dtype=dtype)
    before = [tensor.clone() for tensor in (states, ids, weights)]
    result = prepare_mega_moe_inputs(
        states, ids, weights, capacity=capacity, weight_scale=1.5, impl=impl
    )
    activations, indices, scaled, mask = result
    size = capacity or 3
    assert all(tensor.is_contiguous() for tensor in result if tensor is not None)
    assert indices.dtype == torch.int32 and scaled.dtype == torch.float32
    assert indices.cpu().tolist() == [[4, 7]] + [[0, 1]] * (size - 1)
    assert scaled.cpu().tolist() == [[0, 0.75]] + [[0, 0]] * (size - 1)
    assert activations[:, 0].cpu().tolist() == (
        [1, 0, 0] if capacity is None else [1, 1, 1] + [0] * (capacity - 3)
    )
    if capacity is None:
        assert mask is None
    else:
        assert mask.dtype == torch.int8 and mask.cpu().tolist() == [1] + [0] * (
            capacity - 1
        )
        if capacity == 3:
            assert activations.data_ptr() == states.data_ptr()
    torch.testing.assert_close([states, ids, weights], before, atol=0, rtol=0)


def test_reject_invalid_inputs():
    from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

    data = generate_data((5, 128, 6, 8))
    for capacity in [4, 4097, True]:
        with pytest.raises(ValueError, match="capacity"):
            prepare_mega_moe_inputs(**dict(data, capacity=capacity))
    with pytest.raises(ValueError, match="weight_scale"):
        prepare_mega_moe_inputs(**data, weight_scale=float("inf"))
    with pytest.raises(ValueError, match="topk_weights"):
        prepare_mega_moe_inputs(**dict(data, topk_weights=data["topk_weights"][:, :-1]))
    with pytest.raises(TypeError, match="topk_ids"):
        prepare_mega_moe_inputs(**dict(data, topk_ids=data["topk_ids"].float()))
    with pytest.raises(ValueError, match="stride"):
        prepare_mega_moe_inputs(
            **dict(data, hidden_states=data["hidden_states"][:, ::2])
        )


@pytest.mark.extra_checks
@pytest.mark.parametrize("capacity", [None, 128, 256])
def test_graph_replay_updates_activity(capacity):
    from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

    data = generate_data((128, 4096, 6, capacity))
    for warmup in range(3):
        prepare_mega_moe_inputs(**data)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = prepare_mega_moe_inputs(**data)
    for live in (128, 0, 31, 1):
        data["topk_ids"].copy_(torch.arange(6, dtype=torch.int32).expand(128, 6))
        data["topk_weights"].fill_(0.5)
        data["topk_weights"][live:].zero_()
        data["hidden_states"].add_(1)
        graph.replay()
        torch.npu.synchronize()
        expected = prepare_mega_moe_inputs(**data, impl="torch_native")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
