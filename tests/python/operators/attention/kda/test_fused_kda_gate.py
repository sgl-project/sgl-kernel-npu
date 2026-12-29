import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(32, 12, 128), (128, 8, 128)]


def generate_data(shape, dtype, has_bias):
    tokens, heads, dim = shape
    torch.manual_seed(42)
    return (
        torch.randn(tokens, heads * dim, dtype=dtype),
        torch.randn(heads, dtype=torch.float32) * 0.1,
        torch.randn(heads * dim, dtype=torch.float32) * 0.1 if has_bias else None,
    )


@pytest.mark.parametrize(
    "shape,dtype,has_bias,lower_bound",
    [
        pytest.param(
            (128, 8, 128),
            torch.bfloat16,
            True,
            None,
            id="kimi-linear-48b-a3b-tp4-prefill",
        ),
        pytest.param(
            (32, 12, 128), torch.bfloat16, True, -5.0, id="kimi-k3.1-pro-tp8-verify"
        ),
    ],
)
def test_kda_gate(shape, dtype, has_bias, lower_bound):
    from sgl_kernel_npu.operators.attention.kda import fused_kda_gate

    x, a, bias = generate_data(shape, dtype, has_bias)
    executor = check_accuracy(
        fused_kda_gate,
        args=(x, a, shape[-1]),
        kwargs={"gate_bias": bias, "lower_bound": lower_bound},
    )
    check_performance(
        executor, enable_perf=shape in perf_shape and has_bias and lower_bound is None
    )


def _check_gate_view(op, layout, lower_bound, device=None):
    tokens, heads, dim = 35, 8, 128
    width = heads * dim
    torch.manual_seed(17)
    packed = torch.randn(tokens, 2 * width, dtype=torch.bfloat16, device=device)
    gate = packed[:, width:]
    decay = torch.randn(2 * heads, device=device) * 0.1
    bias = torch.randn(2 * width, device=device) * 0.1
    a = decay[:heads]
    offset = None
    if layout == "channels":
        gate = packed[:, ::2]
    elif layout == "batched":
        gate = gate.view(5, 7, width)
    elif layout == "transpose":
        gate = packed[:, :width].T.contiguous().T
    elif layout == "broadcast":
        gate = packed[:1, :width].expand(tokens, -1)
    elif layout == "parameters":
        gate = gate.contiguous()
        a = decay[::2].view(1, heads, 1, 1)
        offset = bias[1::2]
    actual = op(gate, a, dim, gate_bias=offset, lower_bound=lower_bound)
    expected = op(
        gate.contiguous(),
        a.contiguous(),
        dim,
        gate_bias=offset.contiguous() if offset is not None else None,
        lower_bound=lower_bound,
    )
    assert actual.shape == (*gate.shape[:-1], heads, dim)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "layout",
    ["projection", "channels", "parameters", "transpose", "broadcast", "batched"],
)
@pytest.mark.parametrize("lower_bound", [None, -5.0])
def test_kda_gate_views(layout, lower_bound):
    from sgl_kernel_npu.operators.attention.kda import fused_kda_gate

    _check_gate_view(fused_kda_gate, layout, lower_bound)
