"""Multi-router top-k accuracy, edge-case and selected performance checks.

Production shape is ERNIE 5.5 Flash latent MoE: experts=512, routers=2,
topk=10, FP32 logits (BF16 accepted); CLI options are read through
``performance_context`` because the MoE conftest skips the shared fixture.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

# Install bundled vendor paths before the shared fixture initializes the NPU.
import sgl_kernel_npu  # noqa: F401

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import require_distinct_impls
from tests.python.utils.performance import check_performance, performance_context
from tests.python.utils.standards import AccuracyStandard

EXPERTS, ROUTERS, TOPK = 512, 2, 10

# Triton and torch_native accumulate identical FP32 sigmoid sums; 1e-6 atol /
# 1e-5 rtol absorbs only reduction-order differences, while ids compare exactly.
STANDARD = {"torch.float32": AccuracyStandard(atol=1e-6, rtol=1e-5)}
# ERNIE 5.5 Flash MoE routing decode/prefill performance sweep (MRT-01..06;
# E=512, routers=2, topk=10, FP32, renormalize=True).
PERF_TOKENS = (1, 16, 128, 512, 2048, 8192)
# Supplementary batch sizes covering small-batch, sort-threshold, and tail edges.
TOKEN_EXTRA = {2, 3, 4, 7, 8, 32, 64, 256, 513, 1024, 4096}
TOKEN_IDS = {
    0: "empty",
    1: "production-decode-1",
    16: "production-batched-decode-16",
    17: "production-block-switch-17",
    127: "edge-block-tail-127",
    128: "tokens-128",
    512: "tokens-512",
    2048: "tokens-2048",
    8192: "production-prefill-8192",
}
TOKENS = sorted(set(TOKEN_IDS) | TOKEN_EXTRA)


def generate_logits(
    tokens,
    *,
    dtype=torch.float32,
    mode="normal",
    experts=EXPERTS,
    routers=ROUTERS,
    seed=42,
):
    """Build ``[tokens, routers * experts]`` router logits on the NPU."""
    torch.manual_seed(seed)
    width = routers * experts
    if mode == "normal":
        logits = torch.randn(tokens, width, dtype=torch.float32)
    elif mode == "zero":
        logits = torch.zeros(tokens, width, dtype=torch.float32)
    elif mode == "extreme":
        values = torch.tensor(
            [-1000.0, -100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0, 1000.0],
            dtype=torch.float32,
        )
        indices = torch.arange(tokens * width) % values.numel()
        logits = values[indices].reshape(tokens, width)
    elif mode == "neg_inf":
        logits = torch.full((tokens, width), float("-inf"), dtype=torch.float32)
    elif mode == "same_router":
        half = torch.randn(tokens, experts, dtype=torch.float32)
        logits = torch.cat([half, half], dim=1)
    elif mode == "disjoint_router":
        first = torch.full((tokens, experts), -3.0, dtype=torch.float32)
        second = torch.full((tokens, experts), -6.0, dtype=torch.float32)
        first[:, : experts // 2] = 6.0
        second[:, experts // 2 :] = 3.0
        logits = torch.cat([first, second], dim=1)
    elif mode == "near_tie":
        # Near-zero logits at max sigmoid slope: +/-1e-6 gives ~1e-6 gaps.
        logits = torch.empty(tokens, width, dtype=torch.float32)
        logits[:, ::2] = -1e-6
        logits[:, 1::2] = 1e-6
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return logits.to("npu").to(dtype)


def generate_bias(experts=EXPERTS, *, mode="normal", seed=7):
    torch.manual_seed(seed)
    if mode == "zero":
        return torch.zeros(experts, dtype=torch.float32, device="npu")
    if mode == "normal":
        return torch.randn(experts, dtype=torch.float32, device="npu") * 0.02
    if mode == "flip":
        bias = torch.zeros(experts, dtype=torch.float32, device="npu")
        bias[experts - 1] = 100.0
        bias[experts - 2] = 50.0
        return bias
    if mode == "small":
        bias = torch.zeros(experts, dtype=torch.float32, device="npu")
        bias[0] = 1e-5
        return bias
    if mode == "neg_inf":
        return torch.full((experts,), float("-inf"), dtype=torch.float32, device="npu")
    if mode == "pos_inf":
        bias = torch.zeros(experts, dtype=torch.float32, device="npu")
        for idx in (5, 20, 40):
            if idx < experts:
                bias[idx] = float("inf")
        return bias
    if mode == "partial_neg_inf":
        # Fewer finite entries than topk; remaining picks are ids 4..9.
        bias = torch.full((experts,), float("-inf"), dtype=torch.float32, device="npu")
        finite = min(4, experts)
        bias[:finite] = torch.linspace(
            0.2, 0.8, finite, dtype=torch.float32, device="npu"
        )
        return bias
    raise ValueError(f"Unknown bias mode: {mode}")


def generate_scale(experts=EXPERTS, *, mode="ones", seed=11):
    torch.manual_seed(seed)
    if mode == "ones":
        return torch.ones(experts, dtype=torch.float32, device="npu")
    if mode == "nonuniform":
        return torch.rand(experts, dtype=torch.float32, device="npu") + 0.5
    if mode == "zeros":
        scale = torch.rand(experts, dtype=torch.float32, device="npu")
        scale[::3] = 0.0
        return scale
    raise ValueError(f"Unknown scale mode: {mode}")


def run_case(operator, args, request, *, enable_perf=False, kwargs=None):
    """Accuracy then optional performance, honouring the CLI options."""
    config = request.config
    case_parameters = dict(
        getattr(getattr(request.node, "callspec", None), "params", {}) or {}
    )
    skip = config.getoption("skip_acc_check")
    with performance_context(
        request.node.nodeid,
        case_parameters,
        request.getfixturevalue("record_property"),
        enable_perf=config.getoption("enable_perf"),
        prof_dir=config.getoption("prof_dir"),
        csv_path=config.getoption("csv_path"),
    ):
        executor = check_accuracy(
            operator,
            args=args,
            kwargs=kwargs,
            impl=config.getoption("impl"),
            impl_ref=config.getoption("impl_ref"),
            standard=STANDARD,
            skip_acc_check=False if skip is None else bool(skip),
        )
        check_performance(executor, enable_perf=enable_perf)
    return executor


def run_impl(
    request,
    *,
    tokens=16,
    experts=EXPERTS,
    routers=ROUTERS,
    topk=TOPK,
    renormalize=True,
    logits_mode="normal",
    bias_mode="normal",
    scale_mode="nonuniform",
    dtype=torch.float32,
    seed=42,
    enable_perf=False,
):
    """Generate valid inputs for the public operator and run one case."""
    from sgl_kernel_npu.operators.moe import multi_router_topk

    logits = generate_logits(
        tokens,
        dtype=dtype,
        mode=logits_mode,
        experts=experts,
        routers=routers,
        seed=seed,
    )
    bias = generate_bias(experts, mode=bias_mode)
    scale = generate_scale(experts, mode=scale_mode)
    return run_case(
        multi_router_topk,
        (logits, bias, scale, topk, renormalize),
        request,
        enable_perf=enable_perf,
        kwargs=dict(num_routers=routers),
    )


@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(
            token,
            id=TOKEN_IDS.get(token, f"tokens-{token}"),
            marks=pytest.mark.extra_checks if token in TOKEN_EXTRA else (),
        )
        for token in TOKENS
    ],
)
@pytest.mark.parametrize("renormalize", [True, False], ids=["renorm", "raw"])
def test_model_main_path(tokens, renormalize, request):
    """ERNIE 5.5 Flash production width across decode and prefill sizes."""
    run_impl(
        request,
        tokens=tokens,
        renormalize=renormalize,
        enable_perf=tokens in PERF_TOKENS and renormalize,
    )


SPECIAL_CASES = [
    ("zero", "normal", "ones", False),
    ("extreme", "normal", "nonuniform", False),
    ("neg_inf", "zero", "ones", False),
    ("same_router", "normal", "ones", False),
    ("disjoint_router", "normal", "ones", False),
    ("near_tie", "zero", "ones", False),
    ("near_tie", "small", "ones", False),
    ("normal", "zero", "ones", True),
    ("normal", "flip", "ones", False),
    ("normal", "neg_inf", "ones", True),
    ("normal", "partial_neg_inf", "ones", False),
    ("normal", "pos_inf", "ones", False),
    ("normal", "normal", "zeros", True),
]


@pytest.mark.parametrize(
    "mode,bias_mode,scale_mode",
    [
        pytest.param(
            mode,
            bias_mode,
            scale_mode,
            marks=pytest.mark.extra_checks if extra else (),
            id=f"{mode}-{bias_mode}-{scale_mode}",
        )
        for mode, bias_mode, scale_mode, extra in SPECIAL_CASES
    ],
)
@pytest.mark.parametrize("renormalize", [True, False], ids=["renorm", "raw"])
def test_special_values(mode, bias_mode, scale_mode, renormalize, request):
    """Ties, infinities, router agreement/disagreement, bias and scale."""
    run_impl(
        request,
        tokens=16,
        renormalize=renormalize,
        logits_mode=mode,
        bias_mode=bias_mode,
        scale_mode=scale_mode,
    )


def test_exact_ties_pick_lowest_ids(request):
    """All-equal scores select experts 0..topk-1, matching stable argsort."""
    executor = run_impl(
        request, tokens=8, logits_mode="zero", bias_mode="zero", scale_mode="ones"
    )
    if not bool(request.config.getoption("skip_acc_check")):
        _, topk_ids = executor()
        expected = torch.arange(TOPK, dtype=torch.int32, device="npu").expand_as(
            topk_ids
        )
        assert torch.equal(topk_ids, expected)


def test_bf16_logits(request):
    """BF16 router output is accepted and upcast to FP32 before sigmoid."""
    run_impl(request, tokens=32, dtype=torch.bfloat16)


def test_topk_one_fallback(request):
    """topk=1 exercises the single-slot score-gather fallback path."""
    run_impl(request, tokens=17, topk=1)


def test_non_contiguous_row_stride(request):
    """Padded row stride is honoured without a host-side contiguous copy."""
    from sgl_kernel_npu.operators.moe import multi_router_topk

    width = ROUTERS * EXPERTS
    backing = torch.randn(32, width + 16, dtype=torch.float32, device="npu")
    logits = backing[:, :width]
    assert logits.stride() == (width + 16, 1)
    run_case(
        multi_router_topk,
        (logits, generate_bias(), generate_scale(mode="ones"), TOPK, True),
        request,
        kwargs=dict(num_routers=ROUTERS),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("routers", [1, 2, 4], ids=["r1", "r2", "r4"])
@pytest.mark.parametrize("experts", [128, 512], ids=["e128", "e512"])
@pytest.mark.parametrize("topk", [1, 4, 8, 10], ids=["k1", "k4", "k8", "k10"])
def test_supported_metadata(routers, experts, topk, request):
    """Router/expert/top-k grid; production is routers=2, experts=512, topk=10."""
    run_impl(request, tokens=7, experts=experts, routers=routers, topk=topk, seed=13)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "tokens,experts,routers,topk",
    [
        pytest.param(16, 1024, 2, 10, id="wide-e1024-ub-cap"),
        pytest.param(3, 4096, 1, 10, id="max-e4096-t3"),
        pytest.param(4, 128, 1, 128, id="topk-eq-e128"),
        pytest.param(1, 1, 1, 1, id="min-t1-e1-k1"),
        pytest.param(129, 128, 2, 10, id="prefill-e128-t129"),
        pytest.param(129, 512, 2, 10, id="prefill-prod-e512-t129"),
        pytest.param(1, 4096, 1, 4096, id="worst-case-e4096-k4096"),
    ],
)
def test_tile_budget_extremes(tokens, experts, routers, topk, request):
    """Extreme tile shapes stay within the UB tile budget."""
    run_impl(
        request, tokens=tokens, experts=experts, routers=routers, topk=topk, seed=17
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "tokens,experts,routers,topk",
    [
        pytest.param(7, 3, 1, 2, id="nonpow2-tiny-e3"),
        pytest.param(7, 129, 2, 10, id="nonpow2-e129-masking"),
        pytest.param(128, 513, 2, 10, id="nonpow2-e513-t128"),
        pytest.param(4, 129, 1, 129, id="nonpow2-e129-full-topk"),
    ],
)
def test_non_power_of_two_experts(tokens, experts, routers, topk, request):
    """Expert masking handles non-power-of-two expert counts."""
    run_impl(
        request, tokens=tokens, experts=experts, routers=routers, topk=topk, seed=19
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "tokens,experts,topk,expected",
    [
        pytest.param(1, 512, 10, 1, id="t1-e512-bt1"),
        pytest.param(16, 512, 10, 1, id="t16-threshold-bt1"),
        pytest.param(17, 512, 10, 8, id="t17-switch-bt8"),
        pytest.param(128, 512, 10, 8, id="t128-e512-bt8"),
        pytest.param(129, 512, 10, 8, id="t129-e512-bt8"),
        pytest.param(129, 256, 10, 8, id="t129-e256-bt8"),
        pytest.param(512, 256, 10, 8, id="t512-e256-bt8"),
        pytest.param(513, 256, 10, 8, id="t513-e256-bt8"),
        pytest.param(2048, 256, 10, 8, id="t2048-e256-bt8"),
        pytest.param(129, 1024, 10, 4, id="t129-e1024-ub-cap-bt4"),
        pytest.param(129, 2048, 10, 2, id="t129-e2048-ub-cap-bt2"),
        pytest.param(129, 4096, 10, 1, id="t129-e4096-ub-cap-bt1"),
        pytest.param(1, 4096, 4096, 1, id="t1-e4096-k4096-bt1"),
    ],
)
def test_block_t_boundaries(tokens, experts, topk, expected):
    """BLOCK_T matches the 16-token threshold and the UB tile cap."""
    import triton
    from sgl_kernel_npu.implementation.triton.moe.multi_router_topk import _block_t

    assert (
        _block_t(tokens, triton.next_power_of_2(experts), triton.next_power_of_2(topk))
        == expected
    )


# Hybrid sort path (tokens >= 64, experts >= 64, topk >= 4): covers BF16/FP32,
# renorm on/off, +/-inf biases, all-zero ties, padded row strides, non-pow2, and full topk.
HYBRID_EDGE_CASES = [
    # (tokens, experts, routers, topk, dtype, renormalize, mode, bias_mode, padded, extra)
    (64, 512, 2, 10, torch.bfloat16, True, "normal", "normal", False, False),
    (128, 512, 2, 4, torch.float32, True, "normal", "normal", False, False),
    (128, 512, 2, 4, torch.float32, False, "normal", "normal", False, False),
    (128, 512, 2, 10, torch.float32, True, "normal", "partial_neg_inf", False, False),
    (128, 512, 2, 10, torch.float32, False, "zero", "zero", False, False),
    (128, 129, 3, 7, torch.float32, True, "normal", "normal", True, False),
    (128, 512, 2, 10, torch.float32, True, "normal", "neg_inf", False, True),
    (128, 512, 2, 10, torch.float32, True, "neg_inf", "zero", False, True),
    (64, 512, 2, 10, torch.float32, True, "normal", "pos_inf", False, True),
    (73, 513, 2, 10, torch.bfloat16, False, "normal", "normal", True, True),
    (64, 128, 2, 128, torch.float32, True, "normal", "partial_neg_inf", False, True),
    (64, 4096, 1, 4096, torch.float32, True, "normal", "normal", False, True),
]


@pytest.mark.parametrize(
    "tokens,experts,routers,topk,dtype,renormalize,mode,bias_mode,padded",
    [
        pytest.param(
            tokens,
            experts,
            routers,
            topk,
            dtype,
            renormalize,
            mode,
            bias_mode,
            padded,
            id=(
                f"t{tokens}-e{experts}-r{routers}-k{topk}-"
                f"{'bf16' if dtype == torch.bfloat16 else 'fp32'}-"
                f"{'renorm' if renormalize else 'raw'}-{mode}-{bias_mode}"
                f"{'-pad' if padded else ''}"
            ),
            marks=pytest.mark.extra_checks if extra else (),
        )
        for (
            tokens,
            experts,
            routers,
            topk,
            dtype,
            renormalize,
            mode,
            bias_mode,
            padded,
            extra,
        ) in HYBRID_EDGE_CASES
    ],
)
def test_hybrid_sort_path_edges(
    tokens, experts, routers, topk, dtype, renormalize, mode, bias_mode, padded, request
):
    """Hybrid argsort + UB-gather path matches reference on boundary shapes."""
    width = routers * experts
    logits = generate_logits(
        tokens, experts=experts, routers=routers, mode=mode, dtype=dtype
    )
    if padded:
        buf = torch.randn(tokens, width + 17, dtype=dtype, device="npu")
        buf[:, :width] = logits
        logits = buf[:, :width]
    bias = generate_bias(experts=experts, mode=bias_mode)
    scale = generate_scale(experts=experts, mode="nonuniform")
    from sgl_kernel_npu.operators.moe import multi_router_topk

    run_case(
        multi_router_topk,
        (logits, bias, scale, topk, renormalize),
        request,
        kwargs=dict(num_routers=routers),
    )


def test_graph_replay(request):
    """Fixed-shape graph capture replays over rewritten logits without residue."""
    from sgl_kernel_npu.operators.moe import multi_router_topk

    config = request.config
    impl, impl_ref = config.getoption("impl"), config.getoption("impl_ref")
    require_distinct_impls(multi_router_topk, impl, impl_ref)
    skip_acc = bool(config.getoption("skip_acc_check"))
    logits, bias = generate_logits(16), generate_bias()
    scale = generate_scale(mode="nonuniform")
    kwargs = dict(num_routers=ROUTERS, impl=impl)
    for _ in range(3):
        multi_router_topk(logits, bias, scale, TOPK, True, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = multi_router_topk(logits, bias, scale, TOPK, True, **kwargs)
    for _ in range(5):
        logits.normal_()
        graph.replay()
        torch.npu.synchronize()
        if not skip_acc:
            expected = multi_router_topk(
                logits, bias, scale, TOPK, True, num_routers=ROUTERS, impl=impl_ref
            )
            assert_accuracy(actual, expected, STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "invalid",
    "logits-1d logits-fp16 logits-cpu logits-inner-stride width-not-divisible "
    "experts-too-large topk-zero topk-too-large topk-float topk-bool bias-shape "
    "bias-dtype bias-cpu bias-noncontiguous scale-shape scale-dtype "
    "renormalize-int routers-zero routers-bool routers-float".split(),
)
def test_invalid_arguments(invalid):
    """Contract violations raise before any kernel launches."""
    from sgl_kernel_npu.operators.moe import multi_router_topk

    logits, bias, scale = generate_logits(4), generate_bias(), generate_scale()

    def case(
        logits=logits,
        bias=bias,
        scale=scale,
        topk=TOPK,
        renormalize=True,
        routers=ROUTERS,
    ):
        return logits, bias, scale, topk, renormalize, routers

    cases = {
        "logits-1d": lambda: case(logits=logits.reshape(-1)),
        "logits-fp16": lambda: case(logits=logits.half()),
        "logits-cpu": lambda: case(logits=logits.cpu()),
        "logits-inner-stride": lambda: case(
            logits=torch.randn(4, 2 * ROUTERS * EXPERTS, device="npu")[:, ::2]
        ),
        "width-not-divisible": lambda: case(
            logits=torch.randn(4, ROUTERS * EXPERTS + 1, device="npu")
        ),
        "experts-too-large": lambda: case(
            logits=torch.randn(2, 4097, device="npu"),
            bias=torch.zeros(4097, device="npu"),
            scale=torch.ones(4097, device="npu"),
            topk=4,
            routers=1,
        ),
        "topk-zero": lambda: case(topk=0),
        "topk-too-large": lambda: case(topk=EXPERTS + 1),
        "topk-float": lambda: case(topk=float(TOPK)),
        "topk-bool": lambda: case(topk=True),
        "bias-shape": lambda: case(bias=torch.zeros(EXPERTS - 1, device="npu")),
        "bias-dtype": lambda: case(bias=bias.bfloat16()),
        "bias-cpu": lambda: case(bias=bias.cpu()),
        "bias-noncontiguous": lambda: case(
            bias=torch.zeros(2 * EXPERTS, device="npu")[::2]
        ),
        "scale-shape": lambda: case(scale=torch.ones(EXPERTS + 1, device="npu")),
        "scale-dtype": lambda: case(scale=scale.bfloat16()),
        "renormalize-int": lambda: case(renormalize=1),
        "routers-zero": lambda: case(routers=0),
        "routers-bool": lambda: case(routers=True),
        "routers-float": lambda: case(routers=float(ROUTERS)),
    }
    logits, bias, scale, topk, renormalize, routers = cases[invalid]()
    with pytest.raises((TypeError, ValueError)):
        multi_router_topk(logits, bias, scale, topk, renormalize, num_routers=routers)


@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(8, id="fused-t8"),
        pytest.param(64, id="hybrid-sort-t64"),
    ],
)
def test_inputs_not_modified(tokens, request):
    """The operator must not write to any input tensor on fused or hybrid paths."""
    from sgl_kernel_npu.operators.moe import multi_router_topk

    if bool(request.config.getoption("skip_acc_check")):
        pytest.skip("Accuracy checks are disabled")
    impl = request.config.getoption("impl")
    logits, bias = generate_logits(tokens), generate_bias()
    scale = generate_scale(mode="nonuniform")
    originals = (logits.clone(), bias.clone(), scale.clone())
    multi_router_topk(logits, bias, scale, TOPK, True, num_routers=ROUTERS, impl=impl)
    torch.npu.synchronize()
    assert torch.equal(logits, originals[0])
    assert torch.equal(bias, originals[1])
    assert torch.equal(scale, originals[2])
