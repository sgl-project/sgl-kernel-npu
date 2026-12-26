"""Pin down both BF16 rounding points preceding the shared addition."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(8, 5120), (128, 4096)]


def generate_data(shape, scale):
    return dict(
        shared=torch.randn(shape, dtype=torch.bfloat16),
        routed=torch.randn(shape, dtype=torch.bfloat16),
        scale=scale,
    )


@pytest.mark.parametrize(
    "shape", [*perf_shape, (1, 128), (7, 589), (768, 5120), (0, 4096)]
)
@pytest.mark.parametrize("scale", [2.5, 2.2, -0.3, 0.0])
def test_merge_routed_experts(shape, scale):
    from sgl_kernel_npu.operators.moe import merge_routed_experts_

    executor = check_accuracy(
        merge_routed_experts_,
        kwargs=generate_data(shape, scale),
        mutable_kwargs=("shared",),
        standard={str(torch.bfloat16): AccuracyStandard(0, 0)},
    )
    check_performance(executor, enable_perf=shape in perf_shape and scale == 2.5)


@pytest.mark.parametrize("impl", ["auto", "torch_native"])
def test_scalar_and_product_round_before_the_add(impl):
    from sgl_kernel_npu.operators.moe import merge_routed_experts_

    data = generate_data((19, 257), 2.2)
    shared, routed = data["shared"], data["routed"]
    original = shared.cpu().float()
    values = routed.cpu().float()
    product = (values * 2.203125).bfloat16()
    expected = (original + product.float()).bfloat16()
    assert not torch.equal(expected, (original + values * 2.203125).bfloat16())
    assert not torch.equal(
        expected, (original + (values * 2.2).bfloat16().float()).bfloat16()
    )
    assert merge_routed_experts_(**data, impl=impl) is None
    torch.testing.assert_close(shared.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(routed.cpu().float(), values, rtol=0, atol=0)


def test_invalid_inputs_leave_destination_unchanged():
    from sgl_kernel_npu.operators.moe import merge_routed_experts_

    storage = torch.randn(5, 64, dtype=torch.bfloat16)
    original = storage.clone()
    with pytest.raises(ValueError, match="overlap"):
        merge_routed_experts_(storage[:3], storage[1:4], 2.5)
    with pytest.raises(ValueError, match="contiguous"):
        merge_routed_experts_(storage.T, original.T, 2.5)
    with pytest.raises(ValueError, match="shapes"):
        merge_routed_experts_(storage, original[:1], 2.5)
    with pytest.raises(TypeError, match="bfloat16"):
        merge_routed_experts_(storage, original.float(), 2.5)
    for scale in [float("nan"), float("inf"), True, 1e40]:
        with pytest.raises(ValueError, match="scale"):
            merge_routed_experts_(storage, original, scale)
    torch.testing.assert_close(storage, original, rtol=0, atol=0)


@pytest.mark.extra_checks
@pytest.mark.parametrize("scale", [2.2, 2.5])
def test_replay_uses_current_expert_outputs(scale):
    from sgl_kernel_npu.operators.moe import merge_routed_experts_

    data = generate_data((31, 4099), scale)
    for warmup in range(3):
        merge_routed_experts_(**data)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        merge_routed_experts_(**data)
    for step in range(4):
        data["shared"].normal_()
        data["routed"].normal_()
        reference = data["shared"].clone()
        merge_routed_experts_(reference, data["routed"], scale, impl="torch_native")
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(data["shared"], reference, rtol=0, atol=0)
