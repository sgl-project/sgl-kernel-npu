"""mHC post accuracy and selected-shape performance through public APIs."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

# Install bundled vendor paths before the shared fixture initializes the NPU.
import sgl_kernel_npu  # noqa: F401

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# DeepSeek-V4-Flash: hidden_size=4096, hc_mult=4.
perf_shape = [(1, 4, 4096), (16, 4, 4096)]
mhc_shapes = [
    pytest.param((1, 4, 4096), id="deepseek-v4-flash-decode-t1-hc4-h4096"),
    pytest.param((16, 4, 4096), id="deepseek-v4-flash-decode-t16-hc4-h4096"),
]


def generate_data(shape):
    torch.manual_seed(14)
    tokens, streams, hidden = shape
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    residual = torch.randn(shape, dtype=torch.bfloat16)
    # Fixed independent inputs isolate post accuracy from pre's implementation.
    post = 2 * torch.randn(tokens, streams, dtype=torch.float32).sigmoid()
    comb = torch.randn(tokens, streams, streams, dtype=torch.float32).softmax(-1)
    return x, residual, post, comb


@pytest.mark.parametrize("shape", mhc_shapes)
def test_mhc_post_dpskv4(shape):
    from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4

    args = generate_data(shape)
    executor = check_accuracy(
        mhc_post_dpskv4,
        args=args,
        standard={"torch.bfloat16": AccuracyStandard(atol=0.06, rtol=0.03)},
    )
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_mhc_post_dpskv4_detaches_inference_inputs(monkeypatch, mode):
    import importlib

    module = importlib.import_module(
        "sgl_kernel_npu.operators.hyper_conn.mhc_post_dpskv4"
    )
    seen = {}
    result = object()

    def get_impl(op_name, impl):
        def capture(*args):
            seen["args"] = args
            return result

        return capture

    monkeypatch.setattr(module, "get_impl_by_name", get_impl)
    x = torch.zeros(2, 8)
    inputs = [
        torch.nn.Parameter(torch.zeros(shape))
        for shape in ((2, 4, 8), (2, 4), (2, 4, 4))
    ]
    with getattr(torch, mode)():
        out = module.mhc_post_dpskv4(x, *inputs)
    assert out is result
    assert seen["args"][0] is x
    assert all(not t.requires_grad for t in seen["args"][1:4])
