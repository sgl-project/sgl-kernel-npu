"""Accuracy and graph-replay checks for engram.engram_gate_fwd."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(1, 4, 5120), (8, 4, 5120), (128, 4, 5120)]
BF16_STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.008, rtol=0.008)}


def generate_data(tokens, width, dtype, images=False, value_norm=False):
    torch.manual_seed(42)
    hidden = torch.randn(tokens, 4, width, dtype=dtype)
    kv = torch.randn(tokens, 5, width, dtype=torch.bfloat16)
    wh = torch.randn(4, width, dtype=torch.bfloat16)
    we = torch.randn(4, width, dtype=torch.bfloat16)
    weight = wh.float() * we.float()
    weight_value = None
    if value_norm:
        weight_value = torch.randn(width, dtype=dtype)
    image_mask = None
    if images:
        image_mask = (torch.arange(tokens) % 5) < 2
    return hidden, kv, weight, weight_value, 1e-6, 1e-6, image_mask


@pytest.mark.parametrize(
    "tokens,width",
    [
        pytest.param(1, 5120, id="single-decode"),
        pytest.param(8, 5120, id="decode"),
        pytest.param(128, 5120, id="verify"),
        pytest.param(1, 1024, id="edge-single"),
        pytest.param(7, 5120, id="odd-tokens"),
        pytest.param(0, 5120, id="empty"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("images", [False, True])
def test_engram_gate_fwd(tokens, width, dtype, images):
    from sgl_kernel_npu.operators.engram import engram_gate_fwd

    hidden, kv, weight, weight_value, eps, clamp, image_mask = generate_data(
        tokens, width, dtype, images=images
    )
    args = (hidden, kv, weight, weight_value, eps, clamp)
    kwargs = {
        "save_for_backward": False,
        "image_token_mask": image_mask,
        "inplace": False,
    }
    executor = check_accuracy(
        engram_gate_fwd,
        args=args,
        kwargs=kwargs,
        standard=BF16_STANDARD,
    )
    check_performance(
        executor,
        enable_perf=(tokens, 4, width) in perf_shape
        and dtype == torch.bfloat16
        and not images,
    )


@pytest.mark.parametrize("value_norm", [False, True])
def test_engram_gate_fwd_backward_outputs(value_norm):
    from sgl_kernel_npu.operators.engram import engram_gate_fwd

    hidden, kv, weight, weight_value, eps, clamp, image_mask = generate_data(
        8, 5120, torch.bfloat16, images=True, value_norm=value_norm
    )
    check_accuracy(
        engram_gate_fwd,
        args=(hidden, kv, weight, weight_value, eps, clamp),
        kwargs={
            "save_for_backward": True,
            "image_token_mask": image_mask,
            "inplace": False,
        },
        standard=BF16_STANDARD,
    )


@pytest.mark.extra_checks
def test_engram_gate_fwd_inplace():
    from sgl_kernel_npu.operators.engram import engram_gate_fwd

    hidden, kv, weight, _, eps, clamp, image_mask = generate_data(
        8, 5120, torch.bfloat16, images=True
    )
    executor = check_accuracy(
        engram_gate_fwd,
        kwargs=dict(
            hidden_states=hidden,
            kv=kv,
            weight_xk_fused=weight,
            weight_value=None,
            eps=eps,
            clamp_value=clamp,
            save_for_backward=False,
            image_token_mask=image_mask,
            inplace=True,
        ),
        mutable_kwargs=("hidden_states",),
        standard=BF16_STANDARD,
    )
    assert executor()[0] is hidden


@pytest.mark.extra_checks
def test_engram_gate_fwd_graph_replay():
    from sgl_kernel_npu.operators.engram import engram_gate_fwd

    hidden, kv, weight, _, eps, clamp, image_mask = generate_data(
        8, 5120, torch.bfloat16, images=True
    )
    args = (hidden, kv, weight, None, eps, clamp)
    kwargs = {"save_for_backward": False, "image_token_mask": image_mask}
    executor = make_executor(engram_gate_fwd, args=args, kwargs=kwargs)
    if get_skip_acc_check():
        require_test_impl(engram_gate_fwd, executor.impl)
        pytest.skip("Graph replay accuracy check disabled")
    require_distinct_impls(engram_gate_fwd, executor.impl, executor.impl_ref)
    executor()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = executor()[0]
    for step in range(3):
        hidden.add_(0.125)
        kv.neg_()
        weight.mul_(-1)
        image_mask.zero_()
        image_mask[step] = True
        graph.replay()
        torch.npu.synchronize()
        expected = engram_gate_fwd(*args, **kwargs, impl=executor.impl_ref)[0]
        assert_accuracy(output, expected, BF16_STANDARD)
        assert torch.equal(output[step], hidden[step])
    executor.accuracy_checked = True


@pytest.mark.extra_checks
def test_engram_gate_fwd_ub_fallback():
    from sgl_kernel_npu.operators.engram import engram_gate_fwd
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_arch35_api_ready

    if (
        get_hardware().generation is not Generation.ARCH35
        or not tilelang_arch35_api_ready()
    ):
        pytest.skip("requires TileLang-Ascend on arch35")
    hidden, kv, weight, weight_value, eps, clamp, _ = generate_data(
        1, 16384, torch.bfloat16, value_norm=True
    )
    args = (hidden, kv, weight, weight_value, eps, clamp)
    with pytest.raises(ValueError, match="UB"):
        engram_gate_fwd(*args, impl="tilelang")
    check_accuracy(engram_gate_fwd, args=args, impl="auto", standard=BF16_STANDARD)


@pytest.mark.extra_checks
def test_engram_gate_fwd_validation():
    from sgl_kernel_npu.operators.engram import engram_gate_fwd

    hidden, kv, weight, _, eps, clamp, _ = generate_data(2, 5120, torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        engram_gate_fwd(hidden, kv[:, :4], weight, None, eps, clamp)
    with pytest.raises(ValueError, match="save_for_backward"):
        engram_gate_fwd(
            hidden,
            kv,
            weight,
            None,
            eps,
            clamp,
            save_for_backward=True,
            inplace=True,
        )
    with pytest.raises(ValueError, match="contiguous"):
        non_contiguous_weight = torch.empty(
            (4, 5120 * 2), dtype=torch.float32, device=weight.device
        )[:, ::2]
        engram_gate_fwd(hidden, kv, non_contiguous_weight, None, eps, clamp)
    with pytest.raises(ValueError, match="hidden_size"):
        engram_gate_fwd(
            torch.empty((2, 4, 0), dtype=torch.bfloat16, device=hidden.device),
            torch.empty((2, 5, 0), dtype=torch.bfloat16, device=hidden.device),
            torch.empty((4, 0), dtype=torch.float32, device=hidden.device),
            None,
            eps,
            clamp,
        )
