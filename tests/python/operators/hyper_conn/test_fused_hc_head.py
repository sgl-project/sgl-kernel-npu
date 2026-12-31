"""fused_hc_head accuracy, edge-shape, graph, and performance checks.

Model geometry: ERNIE 5.5 Flash uses M=4, D=4096 (K=16384), BF16 streams, FP32
hc_fn, norm_eps=1e-6, hc_eps=1e-6 and eps_outside_sqrt=True. DeepSeek V4 uses
D=7168 with epsilon inside the square root. Those dimensions are borrowed from
the two model configurations; all token counts below are synthetic scenarios
rather than captured runtime calls. Inputs are synthetic.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from sgl_kernel_npu.operators.hyper_conn import fused_hc_head

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2),
    "torch.float16": AccuracyStandard(atol=1e-3, rtol=1e-3),
}

# ERNIE 5.5 Flash production geometry: M=4, D=4096. Token counts are synthetic
# decode/batch/prefill scenarios, not traced calls; all are monitored for
# performance regression coverage.
_ERNIE_M = 4
_ERNIE_D = 4096
perf_shapes = [
    (1, _ERNIE_M, _ERNIE_D),
    (16, _ERNIE_M, _ERNIE_D),
    (128, _ERNIE_M, _ERNIE_D),
    (512, _ERNIE_M, _ERNIE_D),
    (2048, _ERNIE_M, _ERNIE_D),
]


def generate_data(
    rows,
    hc_mult=4,
    hidden=4096,
    dtype=torch.bfloat16,
    mode="normal",
    eps_outside_sqrt=False,
    norm_eps=1e-6,
    hc_eps=1e-6,
    seed=0,
):
    """Build synthetic fused_hc_head inputs for one test scenario.

    Defaults use the ERNIE 5.5 Flash stream count M=4 and hidden size D=4096;
    token counts are illustrative unless noted by a test parameter ID. ``mode``
    selects a distribution that targets a specific numerical edge case:

    - ``normal``: unit-variance Gaussian streams and a scaled Gaussian hc_fn.
    - ``zero_x``: all-zero streams; RMS denominator reduces to norm_eps.
    - ``tiny_x``: streams scaled by 1e-6; norm_eps dominates the mean square.
    - ``large_x``: streams scaled by 100; tests FP32 accumulation stability.
    - ``stream_scale``: streams scaled by [1, 10, 0.1, 100] across lanes to
      exercise mixed magnitudes and uneven gate weights.
    - ``zero_fn``: zero projection; mixes are zero so gates depend on hc_base.
    - ``zero_scale``: zero hc_scale; projection scaling is disabled.
    - ``negative_base``: negated hc_base; gates move below 0.5.
    - ``saturate_pos``: hc_base filled with 50; sigmoid gates saturate near 1.
    - ``saturate_neg``: hc_base filled with -50; sigmoid gates saturate near 0.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(
        (rows, hc_mult, hidden),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    hc_fn = torch.randn(
        (hc_mult, hc_mult * hidden),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    hc_fn /= math.sqrt(hc_mult * hidden)
    hc_scale = torch.ones(1, dtype=torch.float32, device="cpu")
    hc_base = (
        torch.randn(
            hc_mult,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        * 0.1
    )

    if mode == "normal":
        pass
    elif mode == "zero_x":
        x.zero_()
    elif mode == "tiny_x":
        x.mul_(1e-6)
    elif mode == "large_x":
        x.mul_(100.0)
    elif mode == "stream_scale":
        scale = torch.tensor([1.0, 10.0, 0.1, 100.0], dtype=torch.float32, device="cpu")
        x.mul_(scale[:hc_mult].view(1, hc_mult, 1))
    elif mode == "zero_fn":
        hc_fn.zero_()
    elif mode == "zero_scale":
        hc_scale.zero_()
    elif mode == "negative_base":
        hc_base.neg_()
    elif mode == "saturate_pos":
        hc_base.fill_(50.0)
    elif mode == "saturate_neg":
        hc_base.fill_(-50.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return (
        x.to(dtype).npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        norm_eps,
        hc_eps,
        eps_outside_sqrt,
    )


def _tensors(args):
    return [value for value in args if isinstance(value, torch.Tensor)]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="ernie55-m4-d4096-t1-decode-scenario"),
        pytest.param(16, id="ernie55-m4-d4096-t16-batch-scenario"),
        pytest.param(128, id="ernie55-m4-d4096-t128-batch-scenario"),
        pytest.param(512, id="ernie55-m4-d4096-t512-prefill-scenario"),
        pytest.param(2048, id="ernie55-m4-d4096-t2048-prefill-scenario"),
    ],
)
def test_hc_head_production(rows):
    """Monitored BF16 ERNIE 5.5 Flash geometry; token counts are synthetic."""
    args = generate_data(rows, dtype=torch.bfloat16, eps_outside_sqrt=True)
    executor = check_accuracy(fused_hc_head, args=args, standard=STANDARD)
    check_performance(executor, enable_perf=(rows, _ERNIE_M, _ERNIE_D) in perf_shapes)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(rows=0, eps_outside_sqrt=True), id="empty-tokens-t0"),
        pytest.param(
            dict(rows=1, dtype=torch.float16, eps_outside_sqrt=True),
            id="fp16-single-token",
        ),
        pytest.param(
            dict(rows=7, eps_outside_sqrt=False),
            id="bf16-unaligned-t7-eps-inside",
        ),
        pytest.param(
            dict(rows=1, hc_mult=1, hidden=1, eps_outside_sqrt=True),
            id="minimum-m1-d1",
        ),
        pytest.param(
            dict(rows=16, hc_mult=8, eps_outside_sqrt=True),
            id="eight-stream-m8",
        ),
        pytest.param(
            dict(
                rows=1,
                hc_mult=4,
                hidden=7168,
                eps_outside_sqrt=False,
            ),
            id="dsv4-m4-d7168-eps-inside-decode-scenario",
        ),
    ],
)
def test_hc_head_edges(case):
    """Essential edge shapes, dtype coverage, and epsilon placement."""
    args = generate_data(**case)
    check_accuracy(fused_hc_head, args=args, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "hc_mult,hidden,rows",
    [
        pytest.param(4, 7168, 128, id="dsv4-d7168-m4-t128-batch-scenario"),
        pytest.param(2, 4096, 16, id="generic-m2-d4096-t16"),
        pytest.param(16, 256, 1, id="generic-m16-d256-t1-tile-budget"),
        pytest.param(64, 8, 2, id="generic-m64-d8-t2-max-streams"),
    ],
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_hc_head_cross_model(hc_mult, hidden, rows, eps_outside_sqrt):
    args = generate_data(
        rows,
        hc_mult=hc_mult,
        hidden=hidden,
        eps_outside_sqrt=eps_outside_sqrt,
    )
    check_accuracy(fused_hc_head, args=args, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "mode",
    [
        "zero_x",
        "tiny_x",
        "large_x",
        "stream_scale",
        "zero_fn",
        "zero_scale",
        "negative_base",
        "saturate_pos",
        "saturate_neg",
    ],
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_hc_head_special_values(mode, eps_outside_sqrt):
    args = generate_data(16, mode=mode, eps_outside_sqrt=eps_outside_sqrt)
    check_accuracy(fused_hc_head, args=args, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "norm_eps", [1e-6, 1e-5, 1e-3], ids=["norm-1e-6", "norm-1e-5", "norm-1e-3"]
)
@pytest.mark.parametrize(
    "hc_eps", [0.0, 1e-6, 1e-2], ids=["hc-0", "hc-1e-6", "hc-1e-2"]
)
def test_hc_head_eps(norm_eps, hc_eps):
    args = generate_data(8, eps_outside_sqrt=True, norm_eps=norm_eps, hc_eps=hc_eps)
    check_accuracy(fused_hc_head, args=args, standard=STANDARD)


def test_hc_head_inputs_unchanged():
    if get_skip_acc_check() is True:
        pytest.skip("Output-contract checks are disabled by --skip-acc-check=true")
    impl, _ = get_test_impls()
    require_test_impl(fused_hc_head, impl)
    args = generate_data(64, eps_outside_sqrt=True)
    saved = [value.clone() for value in _tensors(args)]
    output = fused_hc_head(*args, impl=impl)
    assert output.shape == (64, 4096)
    assert output.dtype == torch.bfloat16
    assert output.is_contiguous()
    for value, before in zip(_tensors(args), saved):
        assert torch.equal(value, before)


@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_hc_head_cosine_similarity(eps_outside_sqrt):
    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks are disabled by --skip-acc-check=true")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(fused_hc_head, impl, impl_ref)
    args = generate_data(128, eps_outside_sqrt=eps_outside_sqrt, seed=7)
    output = fused_hc_head(*args, impl=impl).cpu().double().flatten()
    reference = fused_hc_head(*args, impl=impl_ref).cpu().double().flatten()
    cosine = torch.dot(output, reference) / (output.norm() * reference.norm())
    assert cosine >= 0.9999, f"cosine={cosine.item()}"


def test_hc_head_graph_replay():
    impl, impl_ref = get_test_impls()
    skip_acc = get_skip_acc_check() is True
    if skip_acc:
        require_test_impl(fused_hc_head, impl)
    else:
        require_distinct_impls(fused_hc_head, impl, impl_ref)
    args = list(generate_data(16, eps_outside_sqrt=True))
    for _ in range(3):
        fused_hc_head(*args, impl=impl)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fused_hc_head(*args, impl=impl)

    for step in range(3):
        if step:
            args[2].mul_(0.5)
            args[3].add_(0.01)
        graph.replay()
        torch.npu.synchronize()
        if not skip_acc:
            reference = fused_hc_head(*args, impl=impl_ref)
            assert_accuracy(output, reference, STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "bad,error",
    [
        pytest.param("x_non_tensor", TypeError, id="x-type"),
        pytest.param("dim", ValueError, id="x-dim"),
        pytest.param("layout", ValueError, id="x-strided"),
        pytest.param("x_dtype", ValueError, id="x-dtype"),
        pytest.param("x_device", ValueError, id="x-device"),
        pytest.param("hc_mult_too_large", ValueError, id="x-hc-mult-too-large"),
        pytest.param("fn_non_tensor", TypeError, id="fn-type"),
        pytest.param("fn_shape", ValueError, id="fn-shape"),
        pytest.param("fn_dtype", ValueError, id="fn-dtype"),
        pytest.param("scale_non_tensor", TypeError, id="scale-type"),
        pytest.param("scale_dtype", ValueError, id="scale-dtype"),
        pytest.param("scale_shape", ValueError, id="scale-shape"),
        pytest.param("scale_shape_scalar", ValueError, id="scale-shape-scalar"),
        pytest.param("scale_shape_3d", ValueError, id="scale-shape-3d"),
        pytest.param("base_non_tensor", TypeError, id="base-type"),
        pytest.param("base_shape", ValueError, id="base-shape"),
        pytest.param("norm_eps_zero", ValueError, id="norm-eps-zero"),
        pytest.param("norm_eps_nan", ValueError, id="norm-eps-nan"),
        pytest.param("norm_eps_inf", ValueError, id="norm-eps-inf"),
        pytest.param("norm_eps_bool", TypeError, id="norm-eps-bool"),
        pytest.param("norm_eps_str", TypeError, id="norm-eps-str"),
        pytest.param("hc_eps_negative", ValueError, id="hc-eps-neg"),
        pytest.param("hc_eps_nan", ValueError, id="hc-eps-nan"),
        pytest.param("hc_eps_bool", TypeError, id="hc-eps-bool"),
        pytest.param("eps_outside_sqrt_str", TypeError, id="eps-outside-str"),
        pytest.param("eps_outside_sqrt_int", TypeError, id="eps-outside-int"),
    ],
)
def test_hc_head_rejects_invalid_inputs(bad, error):
    if bad == "hc_mult_too_large":
        args = list(generate_data(1, hc_mult=65, hidden=2))
        with pytest.raises(error):
            fused_hc_head(*args)
        return
    args = list(generate_data(2))
    x, hc_fn, hc_scale, hc_base = args[:4]
    device = x.device
    bad_args = {
        "x_non_tensor": (0, "bad"),
        "dim": (0, x.reshape(2, 4 * 4096)),
        "layout": (0, x.transpose(1, 2).contiguous().transpose(1, 2)),
        "x_dtype": (0, x.float()),
        "x_device": (0, x.cpu()),
        "fn_non_tensor": (1, None),
        "fn_shape": (1, hc_fn[:, :-1].contiguous()),
        "fn_dtype": (1, hc_fn.bfloat16()),
        "scale_non_tensor": (2, [1.0]),
        "scale_dtype": (2, hc_scale.bfloat16()),
        "scale_shape": (2, torch.ones(2, dtype=torch.float32, device=device)),
        "scale_shape_scalar": (2, torch.ones((), dtype=torch.float32, device=device)),
        "scale_shape_3d": (
            2,
            torch.ones((1, 1, 1), dtype=torch.float32, device=device),
        ),
        "base_non_tensor": (3, None),
        "base_shape": (3, hc_base[:-1].contiguous()),
        "norm_eps_zero": (4, 0.0),
        "norm_eps_nan": (4, float("nan")),
        "norm_eps_inf": (4, float("inf")),
        "norm_eps_bool": (4, True),
        "norm_eps_str": (4, "1e-6"),
        "hc_eps_negative": (5, -1.0),
        "hc_eps_nan": (5, float("nan")),
        "hc_eps_bool": (5, True),
        "eps_outside_sqrt_str": (6, "false"),
        "eps_outside_sqrt_int": (6, 1),
    }
    index, value = bad_args[bad]
    args[index] = value
    with pytest.raises(error):
        fused_hc_head(*args)
