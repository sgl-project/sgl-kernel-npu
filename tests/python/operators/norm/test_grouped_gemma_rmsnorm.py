"""Public grouped_gemma_rmsnorm operator: Triton default and explicit Ascend C backend."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from sgl_kernel_npu.operators.utils.registry import UnsupportedGenerationError

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
    skip_unless_tilelang_available,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Allow BF16 output rounding around FP32/FP64 computation differences.
BF16_TIGHT = {"torch.bfloat16": AccuracyStandard(atol=0.0, rtol=8e-3)}
STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.005, rtol=0.01)}

# Production decode and prefill shapes selected for performance collection.
perf_shape = [
    (32, 4, 2048),
    (2048, 4, 2048),
]
perf_weight = "per_branch"
perf_2560_rows = [1, 32, 4096]
perf_general_shapes = [(1, 4, 2048), (512, 4, 2048)]

# How long the weight is relative to one group.
WEIGHT_LAYOUTS = [
    "per_branch",  # One slice per branch: the offset cycles over the row.
    "shared",  # One group long: every group uses the same slice.
]


def _supported_generation():
    return get_hardware().generation in {Generation.ARCH22, Generation.ARCH35}


def generate_data(shape, weight_layout, seed=11042026):
    """Create NPU inputs using the device context supplied by conftest."""
    if weight_layout not in WEIGHT_LAYOUTS:
        raise ValueError(f"Unknown weight layout: {weight_layout}")
    rows, branches, width = shape
    torch.npu.manual_seed(seed)
    x = torch.randn(rows, branches * width, dtype=torch.bfloat16)
    length = width if weight_layout == "shared" else branches * width
    weight = (torch.randn(length, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    return x, weight


def _generate_2560_data(rows, row_offset=0):
    generator = torch.Generator(device="cpu").manual_seed(73)
    x = torch.randn(rows + row_offset, 10240, generator=generator, device="cpu").to(
        torch.bfloat16
    )
    weight = (torch.randn(10240, generator=generator, device="cpu") * 0.1).to(
        torch.bfloat16
    )
    # Slice after transfer: SP rank 1 keeps a nonzero offset on the device.
    x = x.to("npu")[row_offset:]
    assert x.is_contiguous() and x.storage_offset() == row_offset * 10240
    return x, weight.to("npu"), 2560, 1e-6


@pytest.mark.parametrize(
    "rows,row_offset",
    [
        pytest.param(1, 0, id="qwen3-8-flash-next-decode-b1-h10240"),
        pytest.param(8, 0, id="qwen3-8-flash-next-decode-b8-h10240"),
        pytest.param(4, 0, id="qwen3-8-flash-next-verify-b1-w4-t4-h10240"),
        pytest.param(32, 0, id="qwen3-8-flash-next-verify-b8-w4-t32-h10240"),
        pytest.param(4096, 0, id="qwen3-8-flash-next-prefill-t4096-h10240"),
        pytest.param(
            512, 512, id="qwen3-8-flash-next-sp8-prefill-local-t512-offset512"
        ),
        pytest.param(0, 0, id="edge-empty"),
        pytest.param(33, 0, id="edge-row-tail-r33"),
        pytest.param(8193, 0, id="edge-large-row-tail-r8193"),
    ],
)
def test_grouped_gemma_rmsnorm_accuracy(rows, row_offset):
    if not _supported_generation():
        pytest.skip("These model operators target arch22 and arch35")
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    args = _generate_2560_data(rows, row_offset)
    saved = None if get_skip_acc_check() else [x.clone() for x in args[:2]]
    executor = check_accuracy(grouped_gemma_rmsnorm, args=args, standard=STANDARD)
    if executor.accuracy_checked:
        assert executor().is_contiguous()
        _assert_unchanged(args, saved)
    check_performance(executor, enable_perf=rows in perf_2560_rows)


@pytest.mark.parametrize(
    "rows", [pytest.param(8, id="qwen3-8-flash-next-decode-r8-h10240")]
)
def test_grouped_gemma_rmsnorm_graph_updates(rows):
    if not _supported_generation():
        pytest.skip("These model operators target arch22 and arch35")
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    args = _generate_2560_data(rows)
    _check_graph_updates(
        grouped_gemma_rmsnorm,
        args,
        [lambda: args[0].mul_(-0.5), lambda: args[1].add_(0.125)],
        standard=STANDARD,
    )


def _generate_general_norm_data(rows, num_groups, group_size):
    generator = torch.Generator(device="cpu").manual_seed(101 + group_size)
    width = num_groups * group_size
    x = (
        torch.randn(rows, width, generator=generator, device="cpu")
        .to(torch.bfloat16)
        .to("npu")
    )
    weight = (
        (torch.randn(width, generator=generator, device="cpu") * 0.1)
        .to(torch.bfloat16)
        .to("npu")
    )
    return x, weight, group_size, 1e-6


@pytest.mark.parametrize("group_size", [2048, 2560])
def test_can_use_grouped_gemma_rmsnorm(group_size):
    if not _supported_generation():
        pytest.skip("These model operators target arch22 and arch35")
    from sgl_kernel_npu.operators.norm import can_use_grouped_gemma_rmsnorm

    x, weight, _, _ = _generate_general_norm_data(1, 4, group_size)
    assert can_use_grouped_gemma_rmsnorm(x, weight, group_size)
    assert not can_use_grouped_gemma_rmsnorm(x, weight[:-1], group_size)
    assert not can_use_grouped_gemma_rmsnorm(x[:, :-1], weight, group_size)
    assert not can_use_grouped_gemma_rmsnorm(x, weight, group_size // 2)


@pytest.mark.parametrize(
    "rows,num_groups,group_size",
    [
        pytest.param(1, 4, 2048, id="qwen4-35b-a3b-decode-r1-g4-d2048-bf16"),
        pytest.param(4, 4, 2048, id="qwen4-35b-a3b-g4-d2048"),
        pytest.param(33, 4, 2048, id="edge-qwen4-row-tail-r33-g4-d2048-bf16"),
        pytest.param(512, 4, 2048, id="qwen4-35b-a3b-r512-g4-d2048-bf16"),
        pytest.param(5, 2, 192, id="general-g2-d192-tail64"),
        pytest.param(3, 5, 3072, id="general-odd-g5-d3072"),
        pytest.param(2, 2, 6144, id="general-large-d6144"),
        pytest.param(4, 3, 100, id="general-unaligned-d100"),
    ],
)
def test_grouped_gemma_rmsnorm_general_shapes(rows, num_groups, group_size):
    if not _supported_generation():
        pytest.skip("These model operators target arch22 and arch35")
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    args = _generate_general_norm_data(rows, num_groups, group_size)
    impl, _ = get_test_impls()
    if impl == "tilelang":
        require_test_impl(grouped_gemma_rmsnorm, "tilelang")
        from sgl_kernel_npu.implementation.tilelang.norm.grouped_gemma_rmsnorm import (
            can_run_grouped_gemma_rmsnorm,
        )

        if not can_run_grouped_gemma_rmsnorm(*args):
            pytest.skip(
                "Shape routes to Triton fallback outside TileLang grouped_gemma_rmsnorm constraints"
            )
    if impl == "ascendc":
        require_test_impl(grouped_gemma_rmsnorm, "ascendc")
        from sgl_kernel_npu.operators.norm.grouped_gemma_rmsnorm import (
            GROUP_SIZE_ALIGNMENT,
            MAX_GROUP_SIZE,
        )

        if group_size % GROUP_SIZE_ALIGNMENT != 0 or group_size > MAX_GROUP_SIZE:
            pytest.skip(
                f"Ascend C grouped_gemma_rmsnorm requires {GROUP_SIZE_ALIGNMENT}-aligned "
                f"group_size <= {MAX_GROUP_SIZE}"
            )
    saved = None if get_skip_acc_check() else [args[0].clone(), args[1].clone()]
    executor = check_accuracy(grouped_gemma_rmsnorm, args=args, standard=STANDARD)
    if executor.accuracy_checked:
        assert executor().is_contiguous()
        _assert_unchanged(args, saved)
    check_performance(
        executor, enable_perf=(rows, num_groups, group_size) in perf_general_shapes
    )


@pytest.mark.parametrize(
    "rows,num_groups,group_size",
    [
        pytest.param(1, 4, 2560, id="triton-decode-r1-g4-d2560"),
        pytest.param(32, 4, 2048, id="triton-verify-r32-g4-d2048"),
        pytest.param(2, 2, 6144, id="triton-wide-r2-g2-d6144"),
    ],
)
def test_grouped_gemma_rmsnorm_triton_explicit(rows, num_groups, group_size):
    """Explicit impl='triton' ensures arch35 CI exercises Triton alongside TileLang."""
    if not _supported_generation():
        pytest.skip("These model operators target arch22 and arch35")
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    args = _generate_general_norm_data(rows, num_groups, group_size)
    saved = None if get_skip_acc_check() else [args[0].clone(), args[1].clone()]
    executor = check_accuracy(
        grouped_gemma_rmsnorm,
        args=args,
        impl="triton",
        impl_ref="torch_native",
        standard=STANDARD,
    )
    if executor.accuracy_checked:
        assert executor().is_contiguous()
        _assert_unchanged(args, saved)


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "rows,num_groups,group_size",
    [
        pytest.param(1, 4, 2560, id="tilelang-decode-r1-g4-d2560"),
        pytest.param(32, 4, 2048, id="tilelang-verify-r32-g4-d2048"),
        pytest.param(2, 2, 6144, id="tilelang-wide-r2-g2-d6144"),
    ],
)
def test_grouped_gemma_rmsnorm_tilelang_explicit(rows, num_groups, group_size):
    """Explicit impl='tilelang' validates TileLang grouped_gemma_rmsnorm on arch35."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    args = _generate_general_norm_data(rows, num_groups, group_size)
    executor = check_accuracy(
        grouped_gemma_rmsnorm,
        args=args,
        impl="tilelang",
        impl_ref="torch_native",
        standard=STANDARD,
    )
    if executor.accuracy_checked:
        assert executor().is_contiguous()
        out_buf = torch.empty_like(args[0])
        ret = grouped_gemma_rmsnorm(*args, out=out_buf, impl="tilelang")
        assert ret is out_buf
        assert torch.equal(out_buf, executor())


@skip_unless_tilelang_available()
def test_grouped_gemma_rmsnorm_tilelang_rejects_unsupported_shapes():
    """Explicit impl='tilelang' must raise ValueError on unsupported shapes or layouts."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    x_bad, w_bad, gs_bad, eps = _generate_general_norm_data(4, 3, 100)
    with pytest.raises(ValueError):
        grouped_gemma_rmsnorm(x_bad, w_bad, gs_bad, eps, impl="tilelang")

    x_ok, w_ok, gs_ok, eps = _generate_general_norm_data(4, 4, 256)
    with pytest.raises(ValueError):
        grouped_gemma_rmsnorm(
            x_ok.reshape(4, 4, 256), w_ok, gs_ok, eps, impl="tilelang"
        )
    with pytest.raises(ValueError):
        grouped_gemma_rmsnorm(
            x_ok, w_ok[:gs_ok].contiguous(), gs_ok, eps, impl="tilelang"
        )


def test_grouped_gemma_rmsnorm_tilelang_unsupported_on_arch22():
    """Explicit impl='tilelang' must raise UnsupportedGenerationError on arch22."""
    if get_hardware().generation is not Generation.ARCH22:
        pytest.skip("arch22-only unsupported-generation check")
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    args = _generate_general_norm_data(4, 4, 256)
    with pytest.raises(UnsupportedGenerationError):
        grouped_gemma_rmsnorm(*args, impl="tilelang")


@skip_unless_tilelang_available()
def test_grouped_gemma_rmsnorm_disable_tilelang_env_fallback(monkeypatch):
    """SGL_NPU_DISABLE_TILELANG=1 forces impl='auto' to Triton while explicit tilelang still runs."""
    import importlib

    norm_op = importlib.import_module(
        "sgl_kernel_npu.operators.norm.grouped_gemma_rmsnorm"
    )
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

    args = _generate_general_norm_data(4, 4, 2560)
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert not tilelang_available()

    orig_triton = norm_op._triton_impl
    triton_calls = []

    def _spy_triton(*a, **kw):
        triton_calls.append(True)
        return orig_triton(*a, **kw)

    with monkeypatch.context() as m:
        m.setattr(norm_op, "_triton_impl", _spy_triton)
        m.setattr(
            norm_op,
            "_get_tilelang_mod",
            lambda: (_ for _ in ()).throw(
                AssertionError("auto must not call TileLang when disabled")
            ),
        )
        executor = check_accuracy(
            grouped_gemma_rmsnorm,
            args=args,
            impl="auto",
            impl_ref="torch_native",
            standard=STANDARD,
        )
        if not executor.accuracy_checked:
            executor()
    assert triton_calls

    check_accuracy(
        grouped_gemma_rmsnorm,
        args=args,
        impl="tilelang",
        impl_ref="torch_native",
        standard=STANDARD,
    )


@pytest.mark.parametrize("weight_layout", WEIGHT_LAYOUTS)
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((32, 4, 2048), id="qwen38-flash-next-decode-32x4x2048"),
        pytest.param((64, 4, 2560), id="qwen38-24l-decode-64x4x2560"),
        pytest.param((2048, 4, 2048), id="qwen38-flash-next-prefill-2048x4x2048"),
        pytest.param((7, 2, 24), id="edge-odd-rows-narrow-group"),
        pytest.param(
            (1, 4, 2048),
            id="qwen38-flash-next-single-row",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param((1, 1, 8), id="edge-minimum", marks=pytest.mark.extra_checks),
        pytest.param(
            (5, 8, 4096), id="edge-maximum-width", marks=pytest.mark.extra_checks
        ),
        pytest.param((0, 4, 2048), id="edge-zero-rows", marks=pytest.mark.extra_checks),
    ],
)
@pytest.mark.parametrize(
    "eps", [1e-6, pytest.param(1e-5, marks=pytest.mark.extra_checks)]
)
def test_grouped_gemma_rmsnorm_ascendc(shape, weight_layout, eps):
    """Explicit Ascend C backend over general widths, layouts and eps values."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    require_test_impl(grouped_gemma_rmsnorm, "ascendc")
    x, weight = generate_data(shape, weight_layout)
    executor = check_accuracy(
        grouped_gemma_rmsnorm,
        args=(x, weight, shape[2], eps),
        impl="ascendc",
        impl_ref="torch_native",
        standard=BF16_TIGHT,
    )
    check_performance(
        executor,
        enable_perf=(
            shape in perf_shape and weight_layout == perf_weight and eps == 1e-6
        ),
    )


@pytest.mark.parametrize(
    "rows", [pytest.param(8, id="qwen3-8-flash-next-decode-r8-h10240")]
)
def test_grouped_gemma_rmsnorm_ascendc_graph_updates(rows):
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    require_test_impl(grouped_gemma_rmsnorm, "ascendc")
    args = _generate_2560_data(rows)
    _check_graph_updates(
        grouped_gemma_rmsnorm,
        args,
        [lambda: args[0].mul_(-0.5), lambda: args[1].add_(0.125)],
        standard=STANDARD,
        kwargs={"impl": "ascendc"},
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((16, 2, 1024), id="decode-16x2048"),
        pytest.param(
            (2048, 2, 1280), id="prefill-2048x2560", marks=pytest.mark.extra_checks
        ),
        pytest.param((1, 1, 16), id="edge-minimum", marks=pytest.mark.extra_checks),
    ],
)
def test_grouped_gemma_rmsnorm_ascendc_defaults(shape):
    """group_size=None and omitted eps must match explicit (row_width, 1e-6)."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    require_test_impl(grouped_gemma_rmsnorm, "ascendc")
    x, weight = generate_data(shape, "per_branch")
    executor = check_accuracy(
        grouped_gemma_rmsnorm,
        args=(x, weight, None),
        impl="ascendc",
        impl_ref="torch_native",
        standard=BF16_TIGHT,
    )
    if executor.accuracy_checked:
        explicit = grouped_gemma_rmsnorm(x, weight, x.shape[-1], 1e-6, impl="ascendc")
        assert torch.equal(executor(), explicit)
        assert torch.equal(grouped_gemma_rmsnorm(x, weight, impl="ascendc"), explicit)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "shape,layout",
    [
        pytest.param((8, 4, 2048), "per_branch", id="qwen38-flash-next-3d-per-branch"),
        pytest.param(
            (8, 4, 2048),
            "shared",
            id="qwen38-flash-next-3d-shared",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            (3, 2, 128),
            "per_branch",
            id="edge-small-3d",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_grouped_gemma_rmsnorm_ascendc_three_dimensional(shape, layout):
    """A [rows, branches, width] input must group identically to the flat view."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    require_test_impl(grouped_gemma_rmsnorm, "ascendc")
    rows, branches, width = shape
    x, weight = generate_data(shape, layout)
    view_3d = x.reshape(rows, branches, width)
    group_arg = None if layout == "shared" else width
    executor = check_accuracy(
        grouped_gemma_rmsnorm,
        args=(view_3d, weight, group_arg, 1e-6),
        impl="ascendc",
        impl_ref="torch_native",
        standard=BF16_TIGHT,
    )
    if executor.accuracy_checked:
        flat = grouped_gemma_rmsnorm(x, weight, width, 1e-6, impl="ascendc")
        assert torch.equal(executor().reshape_as(x), flat)
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["triton", "ascendc", "torch_native"])
def test_grouped_gemma_rmsnorm_out_buffer(impl):
    """Pre-allocated out buffers are written in place without mutating inputs."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    require_test_impl(grouped_gemma_rmsnorm, impl)
    shape = (16, 4, 2048)
    _, branches, width = shape
    x, weight = generate_data(shape, "per_branch")
    baseline = grouped_gemma_rmsnorm(x, weight, width, 1e-6, impl=impl)

    out_kw = torch.full_like(x, -1.0)
    ptr_kw = out_kw.data_ptr()
    ret_kw = grouped_gemma_rmsnorm(x, weight, width, 1e-6, out=out_kw, impl=impl)
    assert ret_kw is out_kw
    assert ret_kw.data_ptr() == ptr_kw
    assert torch.equal(out_kw, baseline)

    out_pos = torch.full_like(x, -1.0)
    ptr_pos = out_pos.data_ptr()
    ret_pos = grouped_gemma_rmsnorm(x, weight, width, 1e-6, out_pos, impl=impl)
    assert ret_pos is out_pos
    assert ret_pos.data_ptr() == ptr_pos
    assert torch.equal(out_pos, baseline)

    n = x.numel()
    pool = torch.empty(2 * n, dtype=torch.bfloat16, device=x.device)
    x_slice = pool[:n].view_as(x)
    x_slice.copy_(x)
    out_slice = pool[n : 2 * n].view_as(x)
    out_slice.fill_(-1.0)
    ptr_slice = out_slice.data_ptr()
    ret_slice = grouped_gemma_rmsnorm(
        x_slice, weight, width, 1e-6, out=out_slice, impl=impl
    )
    assert ret_slice is out_slice
    assert ret_slice.data_ptr() == ptr_slice
    assert torch.equal(out_slice, baseline)
    assert torch.equal(x_slice, x)

    x0 = torch.empty((0, branches * width), dtype=torch.bfloat16, device=x.device)
    out0 = torch.empty((0, branches * width), dtype=torch.bfloat16, device=x.device)
    ret0 = grouped_gemma_rmsnorm(x0, weight, width, 1e-6, out=out0, impl=impl)
    assert ret0 is out0
    assert ret0.shape == (0, branches * width)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case,message",
    [
        pytest.param("non_tensor", "torch.Tensor", id="rejects-non-tensor-out"),
        pytest.param("dtype", "BF16", id="rejects-float32-out"),
        pytest.param("cross_device", "same NPU", id="rejects-cpu-out"),
        pytest.param("shape", "same shape", id="rejects-wrong-shape-out"),
        pytest.param("strided", "contiguous", id="rejects-strided-out"),
        pytest.param("grad", "inference only", id="rejects-requires-grad-out"),
        pytest.param("alias_x", "alias or overlap", id="rejects-out-aliasing-x"),
        pytest.param(
            "alias_weight", "alias or overlap", id="rejects-out-overlapping-weight"
        ),
        pytest.param(
            "partial_overlap", "alias or overlap", id="rejects-partial-overlap-out"
        ),
        pytest.param(
            "zero_row_alias", "alias or overlap", id="rejects-zero-row-self-alias"
        ),
    ],
)
def test_grouped_gemma_rmsnorm_rejects_invalid_out(case, message):
    """Invalid out buffers must raise ValueError before any kernel launch."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    x, weight = generate_data((8, 4, 2048), "per_branch")
    group_size, eps = 2048, 1e-6
    if case == "non_tensor":
        out = "bad"
    elif case == "dtype":
        out = torch.empty_like(x, dtype=torch.float32)
    elif case == "cross_device":
        out = torch.empty_like(x, device="cpu")
    elif case == "shape":
        out = torch.empty((8, 2048), dtype=torch.bfloat16, device=x.device)
    elif case == "strided":
        out = torch.empty((8, 2 * 4 * 2048), dtype=torch.bfloat16, device=x.device)[
            :, : 4 * 2048
        ]
    elif case == "grad":
        out = torch.empty_like(x).requires_grad_(True)
    elif case == "alias_x":
        out = x
    elif case == "alias_weight":
        x = x[:1]
        out = weight.view_as(x)
    elif case == "partial_overlap":
        n = x.numel()
        pool = torch.empty(n + n // 2, dtype=torch.bfloat16, device=x.device)
        x = pool[:n].view_as(x)
        out = pool[n // 2 : n + n // 2].view_as(x)
    elif case == "zero_row_alias":
        x = torch.empty((0, 4 * 2048), dtype=torch.bfloat16, device=x.device)
        out = x
    with pytest.raises(ValueError, match=message):
        grouped_gemma_rmsnorm(x, weight, group_size, eps, out=out)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case,message",
    [
        pytest.param("dtype", "BF16", id="rejects-float16"),
        pytest.param("device", "same NPU", id="rejects-cpu"),
        pytest.param("cross_device", "same NPU", id="rejects-cross-device"),
        pytest.param("rank", "at least 2 dimensions", id="rejects-1d"),
        pytest.param("bool_group", "integer or None", id="rejects-bool-group-size"),
        pytest.param("group_size", "group size", id="rejects-unaligned-group-size"),
        pytest.param("too_wide", "group size", id="rejects-group-size-above-4096"),
        pytest.param("indivisible", "group size", id="rejects-indivisible-row"),
        pytest.param("zero_cols", "group size", id="rejects-zero-last-dim"),
        pytest.param(
            "weight_length", "multiple of the group size", id="rejects-weight-length"
        ),
        pytest.param(
            "weight_period", "weight periods", id="rejects-partial-weight-period"
        ),
        pytest.param("bool_eps", "real number", id="rejects-bool-eps"),
        pytest.param("eps", "eps", id="rejects-nonpositive-eps"),
        pytest.param("nan_eps", "positive and finite", id="rejects-nan-eps"),
        pytest.param("inf_eps", "positive and finite", id="rejects-inf-eps"),
        pytest.param("strided", "contiguous", id="rejects-strided-input"),
        pytest.param("grad", "inference only", id="rejects-requires-grad"),
    ],
)
def test_grouped_gemma_rmsnorm_rejects_inputs(case, message):
    """Unsupported inputs must raise ValueError before any implementation runs."""
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    impl = "ascendc" if case in ("group_size", "too_wide") else "auto"
    if impl == "ascendc":
        require_test_impl(grouped_gemma_rmsnorm, "ascendc")
    x, weight = generate_data((8, 4, 2048), "per_branch")
    group_size, eps = 2048, 1e-6
    if case == "dtype":
        x = x.to(torch.float16)
    elif case == "device":
        x, weight = x.cpu(), weight.cpu()
    elif case == "cross_device":
        weight = weight.cpu()
    elif case == "rank":
        x = x.reshape(-1)
    elif case == "bool_group":
        group_size = True
    elif case == "group_size":
        group_size = 2044
    elif case == "too_wide":
        x = torch.randn(8, 8192, dtype=torch.bfloat16)
        weight = torch.randn(8192, dtype=torch.bfloat16)
        group_size = 8192
    elif case == "indivisible":
        group_size = 1032
    elif case == "zero_cols":
        x = torch.empty((8, 0), dtype=torch.bfloat16)
        weight = torch.randn(2048, dtype=torch.bfloat16)
    elif case == "weight_length":
        weight = torch.randn(2048 + 8, dtype=torch.bfloat16)
    elif case == "weight_period":
        weight = torch.randn(3 * 2048, dtype=torch.bfloat16)
    elif case == "bool_eps":
        eps = True
    elif case == "eps":
        eps = 0.0
    elif case == "nan_eps":
        eps = float("nan")
    elif case == "inf_eps":
        eps = float("inf")
    elif case == "strided":
        x = torch.randn(8, 2 * 4 * 2048, dtype=torch.bfloat16)[:, : 4 * 2048]
    elif case == "grad":
        x = x.requires_grad_()
    with pytest.raises(ValueError, match=message):
        grouped_gemma_rmsnorm(x, weight, group_size, eps, impl=impl)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "eps",
    [0, -1, float("nan"), float("inf"), True],
    ids=["zero", "negative", "nan", "infinite", "boolean"],
)
def test_grouped_gemma_rmsnorm_rejects_epsilon(eps):
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    x, weight, group, _ = _generate_2560_data(0)
    with pytest.raises(ValueError):
        grouped_gemma_rmsnorm(x, weight, group, eps)


def _tensors(args):
    return [value for value in args if isinstance(value, torch.Tensor)]


def _assert_unchanged(args, saved):
    for value, before in zip(_tensors(args), saved):
        torch.testing.assert_close(value, before, atol=0, rtol=0, equal_nan=True)


def _check_graph_updates(
    operator, args, updates, *, standard=None, kwargs=None, compare=None
):
    """Capture a call; compare each replay to an independent reference."""
    kwargs = dict(kwargs or {})
    inputs = _tensors(args)
    pointers = [x.data_ptr() for x in inputs]
    for _ in range(3):
        operator(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = operator(*args, **kwargs)
    check_outputs = get_skip_acc_check() is not True
    for change in [None, *updates]:
        if change is not None:
            change()
        saved = [x.clone() for x in inputs] if check_outputs else None
        graph.replay()
        torch.npu.synchronize()
        assert [x.data_ptr() for x in inputs] == pointers
        if saved is None:
            continue
        if compare is None:
            ref_kwargs = {k: v for k, v in kwargs.items() if k != "impl"}
            reference = operator(*args, **ref_kwargs, impl="torch_native")
            assert_accuracy(output, reference, standard)
        else:
            compare(output)
        _assert_unchanged(args, saved)
    return graph, output
