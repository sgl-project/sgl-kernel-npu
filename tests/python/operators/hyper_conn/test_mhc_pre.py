"""mhc_pre accuracy, shape, edge, and validation checks via public APIs.

Production geometry follows ERNIE 5.5 Flash mHC pre-mixing: hc_mult=4,
hidden=4096, BF16 residual, BF16 norm_weight, eps_outside_sqrt=True,
hc_post_mult_value=2.0 and sinkhorn_repeat=20. DeepSeek V4-style
eps-inside-sqrt cases borrow D=7168; smaller hidden sizes and token counts are
illustrative edge scenarios, not captured runtime calls. Inputs are synthetic.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.hyper_conn import mhc_pre

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {
    "torch.float32": AccuracyStandard(atol=1e-5, rtol=1e-5),
    "torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2),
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
]


def generate_data(
    rows,
    hc_mult=4,
    hidden=256,
    *,
    eps_outside_sqrt=True,
    norm_weight_dtype=None,
    hc_post_mult_value=2.0,
    sinkhorn_repeat=20,
    rms_eps=1e-6,
    hc_pre_eps=1e-6,
    hc_sinkhorn_eps=1e-6,
    norm_eps=1e-6,
    mode="normal",
    seed=0,
):
    """Build synthetic mhc_pre inputs, optionally with a fused RMSNorm weight.

    Defaults use hidden=256 and small token counts as fast illustrative shapes;
    production tests pass hc_mult=4 and hidden=4096. ``mode`` selects a
    distribution for a specific numerical edge case:

    - ``normal``: unit-variance Gaussian residual and scaled projection matrix.
    - ``zero_residual``: all-zero residual; the RMS denominator is rms_eps.
    - ``tiny_residual``: residual scaled by 1e-6; rms_eps dominates mean_sq.
    - ``large_residual``: residual scaled by 50; large FP32 projection inputs.
    - ``stream_scale``: streams scaled linearly from 0.1 to 10; mixed stream
      magnitudes within one token.
    - ``zero_fn``: zero projection matrix; mixes are zero before gating.
    - ``zero_scale``: zero hc_scale; disables projection scaling in all gates.
    - ``saturate_pos``: hc_base filled with 50; sigmoid gates saturate near 1.
    - ``saturate_neg``: hc_base filled with -50; sigmoid gates saturate near 0.

    ``norm_weight_dtype`` of None omits the fused input RMSNorm; BF16 or FP32
    selects the weight dtype. ``rows`` are illustrative token counts unless a
    parameter ID names a scenario.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    hc_mult3 = hc_mult * (2 + hc_mult)
    residual = torch.randn(
        rows, hc_mult, hidden, generator=generator, dtype=torch.float32, device="cpu"
    )
    fn = torch.randn(
        hc_mult3,
        hc_mult * hidden,
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    fn /= math.sqrt(hc_mult * hidden)
    hc_scale = torch.tensor([0.5, 0.75, 1.25], dtype=torch.float32, device="cpu")
    hc_base = (
        torch.randn(hc_mult3, generator=generator, dtype=torch.float32, device="cpu")
        * 0.1
    )

    if mode == "normal":
        pass
    elif mode == "zero_residual":
        residual.zero_()
    elif mode == "tiny_residual":
        residual.mul_(1e-6)
    elif mode == "large_residual":
        residual.mul_(50.0)
    elif mode == "stream_scale":
        scales = torch.linspace(0.1, 10.0, hc_mult, device="cpu").view(1, hc_mult, 1)
        residual.mul_(scales)
    elif mode == "zero_fn":
        fn.zero_()
    elif mode == "zero_scale":
        hc_scale.zero_()
    elif mode == "saturate_pos":
        hc_base.fill_(50.0)
    elif mode == "saturate_neg":
        hc_base.fill_(-50.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    norm_weight = None
    if norm_weight_dtype is not None:
        norm_weight = (
            torch.randn(hidden, generator=generator, dtype=torch.float32, device="cpu")
            * 0.2
            + 1.0
        ).to(norm_weight_dtype)

    residual = residual.to(torch.bfloat16).npu()
    fn = fn.npu()
    hc_scale = hc_scale.npu()
    hc_base = hc_base.npu()
    if norm_weight is not None:
        norm_weight = norm_weight.npu()

    args = (
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    kwargs = {
        "norm_weight": norm_weight,
        "norm_eps": norm_eps if norm_weight is not None else None,
        "eps_outside_sqrt": eps_outside_sqrt,
    }
    return args, kwargs


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="ernie55-m4-d4096-t1-decode-scenario"),
        pytest.param(16, id="ernie55-m4-d4096-t16-batch-scenario"),
        pytest.param(128, id="ernie55-m4-d4096-t128-batch-scenario"),
        pytest.param(512, id="ernie55-m4-d4096-t512-prefill-scenario"),
    ],
)
def test_mhc_pre_production(rows):
    """Monitored ERNIE 5.5 Flash geometry with fused BF16 input RMSNorm."""
    args, kwargs = generate_data(
        rows,
        hc_mult=_ERNIE_M,
        hidden=_ERNIE_D,
        eps_outside_sqrt=True,
        norm_weight_dtype=torch.bfloat16,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
    )
    executor = check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)
    check_performance(executor, enable_perf=(rows, _ERNIE_M, _ERNIE_D) in perf_shapes)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                rows=1,
                hc_mult=1,
                hidden=1,
                eps_outside_sqrt=True,
            ),
            id="minimum-m1-d1",
        ),
        pytest.param(
            dict(rows=5, hc_mult=3, hidden=100, eps_outside_sqrt=True),
            id="unaligned-m3-d100-t5",
        ),
        pytest.param(
            dict(
                rows=7,
                hc_mult=4,
                hidden=256,
                norm_weight_dtype=torch.float32,
                eps_outside_sqrt=True,
            ),
            id="fp32-norm-weight-m4-d256-t7",
        ),
        pytest.param(
            dict(rows=3, hc_mult=4, hidden=256, eps_outside_sqrt=True),
            id="no-norm-weight-m4-d256-t3",
        ),
        pytest.param(
            dict(
                rows=1,
                hc_mult=4,
                hidden=7168,
                norm_weight_dtype=torch.bfloat16,
                eps_outside_sqrt=False,
            ),
            id="dsv4-m4-d7168-eps-inside-decode-scenario",
        ),
    ],
)
def test_mhc_pre_edges(case):
    """Essential edge shapes, optional-norm paths, and epsilon placement."""
    args, kwargs = generate_data(**case)
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "norm_weight_dtype",
    [None, torch.bfloat16, torch.float32],
    ids=["no-norm", "bf16-norm", "fp32-norm"],
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_mhc_pre_norm(norm_weight_dtype, eps_outside_sqrt):
    args, kwargs = generate_data(
        7,
        norm_weight_dtype=norm_weight_dtype,
        eps_outside_sqrt=eps_outside_sqrt,
        hc_post_mult_value=2.5,
        sinkhorn_repeat=5,
    )
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "hc_mult,hidden,rows",
    [
        pytest.param(1, 64, 5, id="edge-m1-d64-t5-min-streams"),
        pytest.param(2, 64, 3, id="edge-m2-d64-t3"),
        pytest.param(2, 256, 16, id="edge-m2-d256-t16"),
        pytest.param(3, 100, 5, id="edge-m3-d100-t5-unaligned"),
        pytest.param(4, 64, 7, id="edge-m4-d64-t7"),
        pytest.param(4, 1024, 3, id="generic-m4-d1024-t3"),
        pytest.param(4, 4096, 1, id="ernie55-m4-d4096-t1-decode-scenario"),
        pytest.param(4, 4096, 7, id="ernie55-m4-d4096-t7-small-batch-scenario"),
        pytest.param(8, 256, 3, id="edge-m8-d256-t3"),
        pytest.param(16, 64, 1, id="edge-m16-d64-t1-tile-budget"),
        pytest.param(64, 8, 2, id="edge-m64-d8-t2-max-streams"),
        pytest.param(4, 256, 128, id="edge-m4-d256-t128-no-norm"),
        pytest.param(21, 8, 2, id="edge-m21-d8-t2-fused-boundary"),
        pytest.param(22, 8, 1, id="edge-m22-d8-t1-fallback-boundary"),
    ],
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_mhc_pre_shapes(hc_mult, hidden, rows, eps_outside_sqrt):
    args, kwargs = generate_data(
        rows,
        hc_mult=hc_mult,
        hidden=hidden,
        eps_outside_sqrt=eps_outside_sqrt,
    )
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "sinkhorn_repeat", [1, 5, 20], ids=["repeat-1", "repeat-5", "repeat-20"]
)
@pytest.mark.parametrize(
    "hc_post_mult_value",
    [0.5, 1.0, 2.0, 3.5],
    ids=["post-0.5", "post-1.0", "post-2.0", "post-3.5"],
)
def test_mhc_pre_sinkhorn_post_options(sinkhorn_repeat, hc_post_mult_value):
    args, kwargs = generate_data(
        4,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
    )
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "rms_eps,hc_pre_eps,hc_sinkhorn_eps,norm_eps",
    [
        pytest.param(1e-6, 0.0, 0.0, 1e-6, id="zero-hc-eps"),
        pytest.param(1e-6, 1e-6, 1e-6, 1e-6, id="default"),
        pytest.param(1e-4, 1e-5, 1e-5, 1e-5, id="medium"),
        pytest.param(1e-2, 1e-2, 1e-2, 1e-3, id="large"),
    ],
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_mhc_pre_eps(rms_eps, hc_pre_eps, hc_sinkhorn_eps, norm_eps, eps_outside_sqrt):
    args, kwargs = generate_data(
        8,
        norm_weight_dtype=torch.bfloat16,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        norm_eps=norm_eps,
        eps_outside_sqrt=eps_outside_sqrt,
    )
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "norm_weight_dtype", [torch.bfloat16, torch.float32], ids=["bf16-norm", "fp32-norm"]
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_mhc_pre_max_hc_mult_norm(norm_weight_dtype, eps_outside_sqrt):
    # Small hidden keeps the hc_mult=64 allocation bounded while exercising
    # the M-block split / UB path; the int64 offset cast covers the documented
    # n=64, D=8192 overflow bound (a full-size case would need an ~8.8 GiB fn).
    args, kwargs = generate_data(
        2,
        hc_mult=64,
        hidden=8,
        norm_weight_dtype=norm_weight_dtype,
        eps_outside_sqrt=eps_outside_sqrt,
    )
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "mode",
    [
        "zero_residual",
        "tiny_residual",
        "large_residual",
        "stream_scale",
        "zero_fn",
        "zero_scale",
        "saturate_pos",
        "saturate_neg",
    ],
)
@pytest.mark.parametrize(
    "eps_outside_sqrt", [False, True], ids=["eps-inside", "eps-outside"]
)
def test_mhc_pre_special_values(mode, eps_outside_sqrt):
    args, kwargs = generate_data(
        8, hidden=128, mode=mode, eps_outside_sqrt=eps_outside_sqrt
    )
    check_accuracy(mhc_pre, args=args, kwargs=kwargs, standard=STANDARD)


def test_mhc_pre_inputs_not_modified():
    if get_skip_acc_check() is True:
        pytest.skip("Output-contract checks are disabled by --skip-acc-check=true")
    impl, _ = get_test_impls()
    require_test_impl(mhc_pre, impl)
    args, kwargs = generate_data(16, hidden=256, norm_weight_dtype=torch.float32)
    tensors = [
        value
        for value in (*args, kwargs["norm_weight"])
        if isinstance(value, torch.Tensor)
    ]
    saved = [value.clone() for value in tensors]
    post_mix, comb_mix, layer_input = mhc_pre(*args, **kwargs, impl=impl)
    assert post_mix.shape == (16, 4, 1)
    assert post_mix.dtype == torch.float32 and post_mix.is_contiguous()
    assert comb_mix.shape == (16, 4, 4)
    assert comb_mix.dtype == torch.float32 and comb_mix.is_contiguous()
    assert layer_input.shape == (16, 256)
    assert layer_input.dtype == torch.bfloat16 and layer_input.is_contiguous()
    for tensor, before in zip(tensors, saved):
        assert torch.equal(tensor, before)


@pytest.mark.parametrize(
    "norm_weight_dtype",
    [
        pytest.param(None, id="no-norm"),
        pytest.param(torch.bfloat16, id="with-norm-bf16"),
    ],
)
def test_mhc_pre_empty_tokens(norm_weight_dtype):
    if get_skip_acc_check() is True:
        pytest.skip("Output-contract checks are disabled by --skip-acc-check=true")
    impl, _ = get_test_impls()
    require_test_impl(mhc_pre, impl)
    args, kwargs = generate_data(
        0, hidden=256, norm_weight_dtype=norm_weight_dtype, eps_outside_sqrt=True
    )
    post_mix, comb_mix, layer_input = mhc_pre(*args, **kwargs, impl=impl)
    assert post_mix.shape == (0, 4, 1) and post_mix.dtype == torch.float32
    assert comb_mix.shape == (0, 4, 4) and comb_mix.dtype == torch.float32
    assert layer_input.shape == (0, 256) and layer_input.dtype == torch.bfloat16
    assert post_mix.is_contiguous() and comb_mix.is_contiguous()
    assert layer_input.is_contiguous()
    assert post_mix.device == comb_mix.device == layer_input.device


@pytest.mark.extra_checks
def test_mhc_pre_impl_registry_and_keyword_only():
    from sgl_kernel_npu.operators.utils.registry import get_impl, list_impls

    require_test_impl(mhc_pre, "auto")
    assert list_impls(mhc_pre) == ["auto", "torch_native", "triton"]
    assert get_impl(mhc_pre, "auto") is get_impl(mhc_pre, "triton")
    assert get_impl(mhc_pre, "auto") is not get_impl(mhc_pre, "torch_native")
    args, kwargs = generate_data(2, hidden=64)
    with pytest.raises(TypeError):
        mhc_pre(*args, "triton", **kwargs)
    with pytest.raises(ValueError):
        mhc_pre(*args, **kwargs, impl="missing")


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case,error",
    [
        pytest.param("residual_non_tensor", TypeError, id="residual-type"),
        pytest.param("residual_dim", ValueError, id="residual-dim"),
        pytest.param("residual_dtype", ValueError, id="residual-dtype"),
        pytest.param("residual_strided", ValueError, id="residual-strided"),
        pytest.param("residual_device", ValueError, id="residual-device"),
        pytest.param("residual_zero_mult", ValueError, id="residual-m0"),
        pytest.param("residual_zero_hidden", ValueError, id="residual-d0"),
        pytest.param(
            "residual_hc_mult_too_large",
            ValueError,
            id="residual-m-too-large",
        ),
        pytest.param("fn_non_tensor", TypeError, id="fn-type"),
        pytest.param("fn_dim", ValueError, id="fn-dim"),
        pytest.param("fn_dtype", ValueError, id="fn-dtype"),
        pytest.param("fn_shape_rows", ValueError, id="fn-shape-rows"),
        pytest.param("fn_shape_cols", ValueError, id="fn-shape-cols"),
        pytest.param("fn_strided", ValueError, id="fn-strided"),
        pytest.param("fn_device", ValueError, id="fn-device"),
        pytest.param("scale_non_tensor", TypeError, id="scale-type"),
        pytest.param("scale_dtype", ValueError, id="scale-dtype"),
        pytest.param("scale_shape", ValueError, id="scale-shape"),
        pytest.param("scale_strided", ValueError, id="scale-strided"),
        pytest.param("scale_device", ValueError, id="scale-device"),
        pytest.param("base_non_tensor", TypeError, id="base-type"),
        pytest.param("base_dtype", ValueError, id="base-dtype"),
        pytest.param("base_shape", ValueError, id="base-shape"),
        pytest.param("base_strided", ValueError, id="base-strided"),
        pytest.param("base_device", ValueError, id="base-device"),
        pytest.param("norm_weight_non_tensor", TypeError, id="norm-weight-type"),
        pytest.param("norm_weight_dtype", ValueError, id="norm-weight-dtype"),
        pytest.param("norm_weight_shape", ValueError, id="norm-weight-shape"),
        pytest.param("norm_weight_strided", ValueError, id="norm-weight-strided"),
        pytest.param("norm_weight_device", ValueError, id="norm-weight-device"),
        pytest.param("norm_weight_missing_eps", ValueError, id="norm-weight-no-eps"),
        pytest.param("rms_eps_zero", ValueError, id="rms-eps-zero"),
        pytest.param("rms_eps_negative", ValueError, id="rms-eps-neg"),
        pytest.param("rms_eps_nan", ValueError, id="rms-eps-nan"),
        pytest.param("rms_eps_inf", ValueError, id="rms-eps-inf"),
        pytest.param("rms_eps_bool", TypeError, id="rms-eps-bool"),
        pytest.param("rms_eps_str", TypeError, id="rms-eps-str"),
        pytest.param("hc_pre_eps_negative", ValueError, id="pre-eps-neg"),
        pytest.param("hc_pre_eps_nan", ValueError, id="pre-eps-nan"),
        pytest.param("hc_pre_eps_inf", ValueError, id="pre-eps-inf"),
        pytest.param("hc_sinkhorn_eps_negative", ValueError, id="sink-eps-neg"),
        pytest.param("hc_sinkhorn_eps_nan", ValueError, id="sink-eps-nan"),
        pytest.param("hc_post_mult_nan", ValueError, id="post-mult-nan"),
        pytest.param("hc_post_mult_inf", ValueError, id="post-mult-inf"),
        pytest.param("hc_post_mult_bool", TypeError, id="post-mult-bool"),
        pytest.param("sinkhorn_repeat_zero", ValueError, id="repeat-zero"),
        pytest.param("sinkhorn_repeat_negative", ValueError, id="repeat-neg"),
        pytest.param("sinkhorn_repeat_bool", TypeError, id="repeat-bool"),
        pytest.param("sinkhorn_repeat_float", TypeError, id="repeat-float"),
        pytest.param("sinkhorn_repeat_str", TypeError, id="repeat-str"),
        pytest.param("eps_outside_sqrt_int", TypeError, id="eps-outside-int"),
        pytest.param("eps_outside_sqrt_str", TypeError, id="eps-outside-str"),
        pytest.param("norm_eps_zero", ValueError, id="norm-eps-zero"),
        pytest.param("norm_eps_negative", ValueError, id="norm-eps-neg"),
        pytest.param("norm_eps_nan", ValueError, id="norm-eps-nan"),
        pytest.param("norm_eps_bool", TypeError, id="norm-eps-bool"),
        pytest.param("norm_eps_str", TypeError, id="norm-eps-str"),
        pytest.param("norm_eps_without_weight", ValueError, id="norm-eps-no-weight"),
    ],
)
def test_mhc_pre_rejects_invalid_inputs(case, error):
    if case == "residual_hc_mult_too_large":
        args, kwargs = generate_data(1, hc_mult=65, hidden=4)
        with pytest.raises(error):
            mhc_pre(*args, **kwargs)
        return
    args, kwargs = generate_data(2, hidden=64)
    args = list(args)
    residual, fn, hc_scale, hc_base = args[:4]
    device = residual.device
    bad_args = {
        "residual_non_tensor": (0, "bad"),
        "residual_dim": (0, residual.reshape(2, 4 * 64)),
        "residual_dtype": (0, residual.float()),
        "residual_strided": (
            0,
            residual.transpose(1, 2).contiguous().transpose(1, 2),
        ),
        "residual_device": (0, residual.cpu()),
        "residual_zero_mult": (0, residual[:, :0, :]),
        "residual_zero_hidden": (0, residual[:, :, :0]),
        "fn_non_tensor": (1, None),
        "fn_dim": (1, fn.reshape(-1)),
        "fn_dtype": (1, fn.bfloat16()),
        "fn_shape_rows": (1, fn[:-1].contiguous()),
        "fn_shape_cols": (1, fn[:, :-1].contiguous()),
        "fn_strided": (1, fn.t().contiguous().t()),
        "fn_device": (1, fn.cpu()),
        "scale_non_tensor": (2, [0.0, 0.0, 0.0]),
        "scale_dtype": (2, hc_scale.bfloat16()),
        "scale_shape": (2, hc_scale[:2].contiguous()),
        "scale_strided": (
            2,
            torch.ones(6, dtype=torch.float32, device=device)[::2],
        ),
        "scale_device": (2, hc_scale.cpu()),
        "base_non_tensor": (3, None),
        "base_dtype": (3, hc_base.bfloat16()),
        "base_shape": (3, hc_base[:-1].contiguous()),
        "base_strided": (
            3,
            torch.ones(2 * hc_base.numel(), dtype=torch.float32, device=device)[::2],
        ),
        "base_device": (3, hc_base.cpu()),
        "rms_eps_zero": (4, 0.0),
        "rms_eps_negative": (4, -1e-6),
        "rms_eps_nan": (4, float("nan")),
        "rms_eps_inf": (4, float("inf")),
        "rms_eps_bool": (4, True),
        "rms_eps_str": (4, "1e-6"),
        "hc_pre_eps_negative": (5, -1e-6),
        "hc_pre_eps_nan": (5, float("nan")),
        "hc_pre_eps_inf": (5, float("inf")),
        "hc_sinkhorn_eps_negative": (6, -1e-6),
        "hc_sinkhorn_eps_nan": (6, float("nan")),
        "hc_post_mult_nan": (7, float("nan")),
        "hc_post_mult_inf": (7, float("inf")),
        "hc_post_mult_bool": (7, True),
        "sinkhorn_repeat_zero": (8, 0),
        "sinkhorn_repeat_negative": (8, -2),
        "sinkhorn_repeat_bool": (8, True),
        "sinkhorn_repeat_float": (8, 2.0),
        "sinkhorn_repeat_str": (8, "2"),
    }
    bad_kwargs = {
        "norm_weight_non_tensor": {"norm_weight": "bad", "norm_eps": 1e-6},
        "norm_weight_dtype": {
            "norm_weight": torch.ones(64, dtype=torch.float16, device=device),
            "norm_eps": 1e-6,
        },
        "norm_weight_shape": {
            "norm_weight": torch.ones(63, dtype=torch.float32, device=device),
            "norm_eps": 1e-6,
        },
        "norm_weight_strided": {
            "norm_weight": torch.ones(128, dtype=torch.bfloat16, device=device)[::2],
            "norm_eps": 1e-6,
        },
        "norm_weight_device": {
            "norm_weight": torch.ones(64, dtype=torch.float32, device="cpu"),
            "norm_eps": 1e-6,
        },
        "norm_weight_missing_eps": {
            "norm_weight": torch.ones(64, dtype=torch.bfloat16, device=device),
            "norm_eps": None,
        },
        "eps_outside_sqrt_int": {"eps_outside_sqrt": 1},
        "eps_outside_sqrt_str": {"eps_outside_sqrt": "true"},
        "norm_eps_without_weight": {"norm_weight": None, "norm_eps": 0.0},
    }
    norm_eps_bad = {
        "norm_eps_zero": 0.0,
        "norm_eps_negative": -1e-6,
        "norm_eps_nan": float("nan"),
        "norm_eps_bool": True,
        "norm_eps_str": "1e-6",
    }
    if case in bad_args:
        index, value = bad_args[case]
        args[index] = value
    elif case in bad_kwargs:
        kwargs.update(bad_kwargs[case])
    elif case in norm_eps_bad:
        kwargs["norm_weight"] = torch.ones(64, dtype=torch.bfloat16, device=device)
        kwargs["norm_eps"] = norm_eps_bad[case]
    else:
        raise AssertionError(f"Unhandled case: {case}")
    with pytest.raises(error):
        mhc_pre(*args, **kwargs)
