"""mHC pre accuracy and selected-shape performance through public APIs."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

# Install bundled vendor paths before the shared fixture initializes the NPU.
import sgl_kernel_npu

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

MC_PRE_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.03, rtol=0.03),
    "torch.float32": AccuracyStandard(atol=0.03, rtol=0.03),
}

# DeepSeek-V4-Flash: hidden_size=4096, hc_mult=4.
perf_shape = [(1, 4, 4096), (16, 4, 4096)]
mhc_shapes = [
    pytest.param((1, 4, 4096), id="deepseek-v4-flash-decode-t1-hc4-h4096"),
    pytest.param((16, 4, 4096), id="deepseek-v4-flash-decode-t16-hc4-h4096"),
]


def generate_data(shape):
    torch.manual_seed(11)
    _, streams, hidden = shape
    width = streams * (streams + 2)
    x = torch.randn(shape, dtype=torch.bfloat16)
    fn = torch.randn(width, streams * hidden, dtype=torch.float32) * 0.01
    scale = torch.ones(3, dtype=torch.float32)
    base = torch.zeros(width, dtype=torch.float32)
    return (x, fn, scale, base, streams, 20, 1e-6, 1e-6)


@pytest.mark.parametrize("shape", mhc_shapes)
def test_mhc_pre_dpskv4(shape):
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    args = generate_data(shape)
    executor = check_accuracy(mhc_pre_dpskv4, args=args, standard=MC_PRE_STANDARD)
    check_performance(executor, enable_perf=shape in perf_shape)


HAS_SINKHORN_V2 = any(
    "mhc_pre_sinkhorn_v2" in item["ops"]
    for item in getattr(sgl_kernel_npu, "_manifest", {}).get("third_party", ())
)


@pytest.mark.skipif(not HAS_SINKHORN_V2, reason="requires bundled MhcPreSinkhornV2")
@pytest.mark.parametrize("shape", mhc_shapes)
@pytest.mark.parametrize("return_pre", [False, True], ids=["default", "return-pre"])
def test_mhc_pre_dpskv4_dsv41(shape, return_pre):
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    args = generate_data(shape)
    executor = check_accuracy(
        mhc_pre_dpskv4,
        args=args,
        kwargs={"return_pre": return_pre},
        impl="cann_ops_transformers_cann920_v2",
        impl_ref="torch_native",
        standard=MC_PRE_STANDARD,
    )
    check_performance(executor, enable_perf=shape in perf_shape and not return_pre)


def test_mhc_pre_dpskv4_pre_outputs_rejected():
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    args = generate_data((1, 4, 4096))
    with pytest.raises(ValueError, match="require impl"):
        mhc_pre_dpskv4(*args, return_pre=True, impl="cann_ops_transformers_cann920")
    with pytest.raises(ValueError, match="require impl"):
        mhc_pre_dpskv4(
            *args, pre_mix=torch.zeros(1, 4), impl="cann_recipes_infer_cann910"
        )


@pytest.mark.skipif(not HAS_SINKHORN_V2, reason="requires bundled MhcPreSinkhornV2")
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(10, id="draft-decode"),
        pytest.param(12, id="target-verify"),
        pytest.param(512, id="prefill"),
    ],
)
def test_mhc_pre_dpskv4_premix_graph_replay(tokens):
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    with torch.device("cpu"):
        x, fn, scale, base, *_ = generate_data((tokens, 4, 5120))
        scale = torch.tensor([0.1, 0.2, 0.3])
        premix = torch.zeros(tokens, 4)
        premix[:, 0] = 1
    x_npu, fn_npu, scale_npu, base_npu, premix_npu = (
        t.npu() for t in (x, fn, scale, base, premix)
    )

    def run():
        return mhc_pre_dpskv4(
            x_npu,
            fn_npu,
            scale_npu,
            base_npu,
            4,
            20,
            1e-6,
            1e-20,
            pre_mix=premix_npu,
            return_pre=True,
        )

    torch.testing.assert_close(run()[0].cpu(), x[:, 0], atol=0, rtol=0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    for _ in range(2):
        with torch.device("cpu"):
            x = torch.randn_like(x)
            premix = torch.rand_like(premix)
        x_npu.copy_(x)
        premix_npu.copy_(premix)
        graph.replay()
        torch.npu.synchronize()
        expected = mhc_pre_dpskv4(
            x,
            fn,
            scale,
            base,
            4,
            20,
            1e-6,
            1e-20,
            pre_mix=premix,
            return_pre=True,
            impl="torch_native",
        )
        torch.testing.assert_close(output[0].cpu(), expected[0], atol=2e-4, rtol=8e-3)
        for actual, reference in zip(output[1:], expected[1:], strict=True):
            torch.testing.assert_close(actual.cpu(), reference, atol=2e-4, rtol=2e-4)


@pytest.mark.extra_checks
@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
@pytest.mark.parametrize("premix_case", ["none", "tensor", "return_pre"])
def test_mhc_pre_dpskv4_detaches_inference_inputs(monkeypatch, mode, premix_case):
    import importlib

    module = importlib.import_module(
        "sgl_kernel_npu.operators.hyper_conn.mhc_pre_dpskv4"
    )
    seen = {}
    result = object()

    def get_impl(op_name, impl):
        seen["impl"] = impl

        def capture(*args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
            return result

        return capture

    monkeypatch.setattr(module, "get_impl_by_name", get_impl)
    x = torch.zeros(2, 4, 8)
    weights = [
        torch.nn.Parameter(torch.zeros(shape)) for shape in ((24, 32), (3,), (24,))
    ]
    pre_mix = torch.nn.Parameter(torch.zeros(2, 4)) if premix_case == "tensor" else None
    return_pre = premix_case == "return_pre"
    with getattr(torch, mode)():
        out = module.mhc_pre_dpskv4(
            x, *weights, 4, 20, 1e-6, 1e-6, pre_mix=pre_mix, return_pre=return_pre
        )
    assert out is result
    assert seen["args"][0] is x
    assert all(not t.requires_grad for t in seen["args"][1:4])
    if premix_case == "none":
        assert seen["impl"] == "auto"
        assert "pre_mix" not in seen["kwargs"]
    else:
        assert seen["impl"] == "cann_ops_transformers_cann920_v2"
        assert seen["kwargs"]["return_pre"] is return_pre
        if pre_mix is None:
            assert seen["kwargs"]["pre_mix"] is None
        else:
            assert not seen["kwargs"]["pre_mix"].requires_grad
