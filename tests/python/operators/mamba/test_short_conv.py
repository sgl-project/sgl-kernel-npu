"""General dilated depthwise 1D short convolution: [B, C, (K-1)*D + W] -> [B, W, C].

Reference: native NPU F.conv1d outside capture. BF16 atol=rtol=.02;
FP16 atol=rtol=.003. State writes and SiLU belong to framework tests.
Covers Qwen3.8-Flash-Next and Qwen4 PLE shapes (C=10240 or 8192, K=4, D=3) as
well as general (C, K, D, W) shapes via both the packed (W <= 4, T <= 16) and
runtime-(T, W) tiled kernels. Inputs are synthetic, not captured tensors.
"""

import pytest
import torch
from sgl_kernel_npu.operators.mamba import short_conv
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These model operators target arch22 and arch35",
)

STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.02, rtol=0.02),
    "torch.float16": AccuracyStandard(atol=0.003, rtol=0.003),
}
perf_shape = [
    (1, 1, True, 10240),
    (8, 1, True, 10240),
    (8, 4, False, 10240),
    (1, 6, False, 10240),
    (1, 1, True, 8192),
    (2, 4, False, 8192),
]


def generate_data(batch, width, dtype, channels=10240):
    torch.manual_seed(42)
    return (
        torch.randn(batch, channels, 9 + width, dtype=dtype),
        torch.randn(channels, 1, 4, dtype=dtype),
        3,
    )


@pytest.mark.parametrize(
    "batch,width,single,dtype,channels",
    [
        pytest.param(
            1,
            1,
            True,
            torch.bfloat16,
            10240,
            id="qwen3-8-flash-next-decode-b1-w1-c10240-bf16",
        ),
        pytest.param(
            8,
            1,
            True,
            torch.bfloat16,
            10240,
            id="qwen3-8-flash-next-decode-b8-w1-c10240-bf16",
        ),
        pytest.param(
            1,
            4,
            False,
            torch.bfloat16,
            10240,
            id="qwen3-8-flash-next-mtp-b1-w4-c10240-bf16",
        ),
        pytest.param(
            8,
            4,
            False,
            torch.bfloat16,
            10240,
            id="qwen3-8-flash-next-mtp-b8-w4-c10240-bf16",
        ),
        pytest.param(
            3,
            1,
            True,
            torch.bfloat16,
            10240,
            id="qwen3-8-flash-next-attn-dp-uneven-local-b3-w1-c10240-bf16",
        ),
        pytest.param(
            0, 1, True, torch.bfloat16, 10240, id="edge-empty-flat-output-c10240-bf16"
        ),
        pytest.param(
            0, 4, False, torch.bfloat16, 10240, id="edge-empty-token-output-c10240-bf16"
        ),
        pytest.param(
            3, 1, False, torch.bfloat16, 10240, id="edge-w1-token-output-c10240-bf16"
        ),
        pytest.param(3, 2, False, torch.bfloat16, 10240, id="edge-width2-c10240-bf16"),
        pytest.param(3, 3, False, torch.bfloat16, 10240, id="edge-width3-c10240-bf16"),
        pytest.param(
            65, 4, False, torch.bfloat16, 10240, id="edge-batch-tail-b65-c10240-bf16"
        ),
        pytest.param(
            1, 5, False, torch.bfloat16, 10240, id="edge-first-wide-window-c10240-bf16"
        ),
        pytest.param(
            1,
            6,
            False,
            torch.bfloat16,
            10240,
            id="qwen3-8-flash-next-verify-b1-w6-c10240-bf16",
        ),
        pytest.param(
            3, 7, False, torch.float16, 10240, id="edge-aligned-history-w7-c10240-fp16"
        ),
        pytest.param(
            1, 8, False, torch.bfloat16, 10240, id="edge-max-width-b1-c10240-bf16"
        ),
        pytest.param(
            8, 8, False, torch.bfloat16, 10240, id="edge-max-width-b8-c10240-bf16"
        ),
        pytest.param(1, 1, True, torch.float16, 10240, id="edge-width1-c10240-fp16"),
        pytest.param(3, 2, False, torch.float16, 10240, id="edge-width2-c10240-fp16"),
        pytest.param(3, 3, False, torch.float16, 10240, id="edge-width3-c10240-fp16"),
        pytest.param(8, 4, False, torch.float16, 10240, id="edge-width4-c10240-fp16"),
        pytest.param(
            1, 1, True, torch.bfloat16, 8192, id="qwen4-decode-b1-w1-c8192-bf16"
        ),
        pytest.param(2, 4, False, torch.bfloat16, 8192, id="qwen4-b2-w4-c8192-bf16"),
        pytest.param(
            1,
            8,
            False,
            torch.bfloat16,
            8192,
            id="edge-qwen4-max-width-b1-w8-c8192-bf16",
        ),
    ],
)
def test_short_conv_accuracy(batch, width, single, dtype, channels):
    # For W=4, 13 input positions produce four output tokens.
    args = generate_data(batch, width, dtype, channels)
    saved = [x.clone() for x in args[:2]]
    executor = check_accuracy(
        short_conv, args=args, kwargs={"single_token": single}, standard=STANDARD
    )
    out = executor()
    assert out.shape == ((batch, channels) if single else (batch, width, channels))
    assert out.is_contiguous()
    _assert_unchanged(args, saved)
    check_performance(
        executor,
        enable_perf=(batch, width, single, channels) in perf_shape
        and dtype == torch.bfloat16,
    )


@pytest.mark.parametrize(
    "batch,width,single,dtype",
    [
        pytest.param(
            1, 1, True, torch.bfloat16, id="qwen3-8-flash-next-decode-b1-w1-bf16"
        ),
        pytest.param(
            8, 1, True, torch.bfloat16, id="qwen3-8-flash-next-decode-b8-w1-bf16"
        ),
        pytest.param(
            8, 4, False, torch.bfloat16, id="qwen3-8-flash-next-mtp-b8-w4-bf16"
        ),
        pytest.param(
            1, 4, False, torch.bfloat16, id="qwen3-8-flash-next-verify-b1-w4-bf16"
        ),
        pytest.param(
            1, 6, False, torch.bfloat16, id="qwen3-8-flash-next-verify-b1-w6-bf16"
        ),
        pytest.param(8, 8, False, torch.bfloat16, id="edge-max-width-graph"),
    ],
)
def test_short_conv_graph_updates(batch, width, single, dtype):
    args = generate_data(batch, width, dtype)
    _check_graph_updates(
        short_conv,
        args,
        [lambda: args[0].mul_(-0.7), lambda: args[1].mul_(0.3)],
        standard=STANDARD,
        kwargs={"single_token": single},
    )


@pytest.mark.parametrize(
    "batch,channels,kernel_size,dilation,width,single",
    [
        pytest.param(1, 8192, 4, 3, 1, True, id="qwen4-35b-a3b-decode-b1-c8192"),
        pytest.param(4, 8192, 4, 3, 4, False, id="qwen4-35b-a3b-mtp-b4-c8192"),
        pytest.param(2, 3000, 4, 3, 3, False, id="general-non-aligned-c3000"),
        pytest.param(3, 123, 3, 2, 2, False, id="general-odd-c123-k3-d2"),
        pytest.param(2, 4096, 5, 1, 6, False, id="general-k5-d1-w6"),
        pytest.param(2, 256, 4, 3, 40, False, id="tiled-multi-w-tile-k4-d3-w40"),
        pytest.param(2, 256, 16, 1, 4, False, id="tiled-long-history-k16-d1-w4"),
    ],
)
def test_short_conv_general_shapes(
    batch, channels, kernel_size, dilation, width, single
):
    torch.manual_seed(99 + channels)
    t = (kernel_size - 1) * dilation + width
    args = (
        torch.randn(batch, channels, t, dtype=torch.bfloat16, device="npu"),
        torch.randn(channels, 1, kernel_size, dtype=torch.bfloat16, device="npu"),
        dilation,
    )
    saved = [x.clone() for x in args[:2]]
    executor = check_accuracy(
        short_conv, args=args, kwargs={"single_token": single}, standard=STANDARD
    )
    out = executor()
    assert out.shape == ((batch, channels) if single else (batch, width, channels))
    assert out.is_contiguous()
    _assert_unchanged(args, saved)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "bad",
    [
        "dtype",
        "channels",
        "weight_mid_dim",
        "dilation",
        "bool_dilation",
        "width",
        "layout",
        "single",
    ],
)
def test_short_conv_rejects_metadata(bad):
    x, weight, dilation = generate_data(1, 4, torch.bfloat16)
    kwargs = {}
    if bad == "dtype":
        weight = weight.float()
    elif bad == "channels":
        x = x[:, :-1].contiguous()
    elif bad == "weight_mid_dim":
        weight = torch.randn(10240, 2, 4, dtype=weight.dtype, device=weight.device)
    elif bad == "dilation":
        dilation = 0
    elif bad == "bool_dilation":
        dilation = True
    elif bad == "width":
        x = x[:, :, :9].contiguous()
    elif bad == "layout":
        x = torch.stack((x, x), -1)[..., 0]
    elif bad == "single":
        kwargs["single_token"] = True
    with pytest.raises(ValueError):
        short_conv(x, weight, dilation, **kwargs)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "width", [1, 2, 3, 4], ids=["decode", "verify2", "verify3", "verify4"]
)
def test_short_conv_storage_offsets_and_padding(width):
    x, weight, dilation = generate_data(3, width, torch.bfloat16)
    backing = torch.full((x.numel() + 3,), 7, dtype=x.dtype)
    x = backing[3:].view_as(x).copy_(x)
    x[1, :, 9:] = 0
    x[2] = 0
    before = backing.clone()
    check_accuracy(short_conv, args=(x, weight, dilation), standard=STANDARD)
    torch.testing.assert_close(backing, before, atol=0, rtol=0)


def _tensors(args):
    return [value for value in args if isinstance(value, torch.Tensor)]


def _assert_unchanged(args, saved):
    for value, before in zip(_tensors(args), saved):
        torch.testing.assert_close(value, before, atol=0, rtol=0, equal_nan=True)


def _check_graph_updates(
    operator, args, updates, *, standard=None, kwargs=None, compare=None
):
    """Capture the public default; compare each replay to an independent reference.

    updates mutate contents at stable addresses. References run outside capture.
    compare can supply a semantic comparator for nonunique TopK outputs.
    """
    kwargs = dict(kwargs or {})
    inputs = _tensors(args)
    pointers = [x.data_ptr() for x in inputs]
    for _ in range(3):
        operator(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = operator(*args, **kwargs)
    for change in [None, *updates]:
        if change is not None:
            change()
        saved = [x.clone() for x in inputs]
        graph.replay()
        torch.npu.synchronize()
        if compare is None:
            reference = operator(*args, **kwargs, impl="torch_native")
            assert_accuracy(output, reference, standard)
        else:
            compare(output)
        assert [x.data_ptr() for x in inputs] == pointers
        _assert_unchanged(args, saved)
    return graph, output
