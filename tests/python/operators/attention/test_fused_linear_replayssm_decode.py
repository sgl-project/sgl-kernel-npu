"""Public API accuracy and performance tests for fused_linear_replayssm_decode."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Borrowed model dimensions (not traced production calls):
# - (16, 8, 24, 128, 128): Qwen3.8-27B TP=2 GDN decode shape.
# - (16, 8, 8, 128, 128): Kimi-Linear-48B-A3B TP=4 KDA decode shape.
perf_shape = [
    (16, 8, 24, 128, 128),
    (16, 8, 8, 128, 128),
]


def _step_inputs(batch, h, hv, k, v, dtype, is_kda, seed):
    torch.manual_seed(seed)
    mixed_qkv = torch.randn(batch, 2 * h * k + hv * v, dtype=dtype)
    if is_kda:
        a = (torch.randn(batch, hv, k, dtype=dtype) * 0.5).contiguous()
    else:
        a = torch.randn(batch, hv, dtype=dtype) * 0.5
    b = torch.randn(batch, hv, dtype=dtype)
    return mixed_qkv, a, b


def generate_test_data(
    shape,
    cache_len,
    is_kda,
    state_dtype,
    ring_dtype=None,
    dt_bias_dtype=torch.float32,
    io_dtype=torch.bfloat16,
    strided_state=False,
    seed=42,
):
    batch, h, hv, k, v = shape
    ring_dtype = state_dtype if ring_dtype is None else ring_dtype
    torch.manual_seed(seed)
    A_log = (torch.randn(hv, dtype=torch.float32) * 0.3).contiguous()
    dt_bias = (
        torch.randn(hv, k, dtype=dt_bias_dtype) * 0.1
        if is_kda
        else torch.randn(hv, dtype=dt_bias_dtype) * 0.1
    ).contiguous()

    indices = torch.arange(batch, dtype=torch.int32)
    if batch > 1:
        # Negative slot sentinel checks padded-row zeroing and slot-0 isolation.
        indices[-1] = -1

    base_state = torch.randn(batch, hv, v, k, dtype=state_dtype) * 0.1
    if strided_state:
        backing = torch.zeros(batch * 2, hv, v, k, dtype=state_dtype)
        state = backing[::2]
        state.copy_(base_state)
    else:
        state = base_state

    d_cache = torch.zeros(batch, hv, cache_len, v, dtype=ring_dtype)
    k_cache = torch.zeros(batch, h, cache_len, k, dtype=ring_dtype)
    g_shape = (batch, hv, cache_len, k) if is_kda else (batch, hv, cache_len)
    g_cache = torch.zeros(*g_shape, dtype=torch.float32)
    return A_log, dt_bias, indices, state, d_cache, k_cache, g_cache


def _tol_for(state_dtype, ring_dtype):
    if state_dtype == torch.float32 and ring_dtype == torch.float32:
        std = AccuracyStandard(atol=2e-3, rtol=2e-3)
    elif torch.float16 in (state_dtype, ring_dtype):
        std = AccuracyStandard(atol=5e-3, rtol=5e-3)
    else:
        std = AccuracyStandard(atol=2e-2, rtol=2e-2)
    return {
        "torch.float32": std,
        "torch.float16": std,
        "torch.bfloat16": std,
    }


@pytest.mark.parametrize(
    "shape,is_kda",
    [
        # Borrowed Qwen3.8-27B TP=2 GDN dimensions (not a traced call).
        pytest.param((16, 8, 24, 128, 128), False, id="qwen3-8-27b-tp2-gdn-decode"),
        # Borrowed Kimi-Linear-48B-A3B TP=4 KDA dimensions (not a traced call).
        pytest.param((16, 8, 8, 128, 128), True, id="kimi-linear-tp4-kda-decode"),
        # Edge case: odd batch, unaligned V=48, K=64, and negative padded slot.
        pytest.param((5, 2, 4, 64, 48), False, id="edge-gdn-dim64-v48-pad"),
        pytest.param((5, 2, 4, 64, 48), True, id="edge-kda-dim64-v48-pad"),
    ],
)
@pytest.mark.parametrize("cache_len", [1, 16])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_fused_linear_replayssm_decode(shape, is_kda, cache_len, state_dtype):
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    batch, h, hv, k, v = shape
    scale = k**-0.5
    io_dtype = torch.bfloat16
    ring_dtype = state_dtype

    impl, impl_ref = get_test_impls()
    accuracy_checked = get_skip_acc_check() is not True
    if accuracy_checked:
        require_distinct_impls(fused_linear_replayssm_decode, impl, impl_ref)
    else:
        require_test_impl(fused_linear_replayssm_decode, impl)

    A_log, dt_bias, indices, init_state, d_init, k_init, g_init = generate_test_data(
        shape, cache_len, is_kda, state_dtype, ring_dtype=ring_dtype
    )
    standard = _tol_for(state_dtype, ring_dtype)

    if accuracy_checked:
        ref_state, act_state = init_state.clone(), init_state.clone()
        ref_d, act_d = d_init.clone(), d_init.clone()
        ref_k, act_k = k_init.clone(), k_init.clone()
        ref_g, act_g = g_init.clone(), g_init.clone()
        write_pos = torch.zeros(batch, dtype=torch.int32)

        num_steps = max(cache_len + 4, 6)
        force_flush_steps = {min(3, num_steps - 1)} if cache_len > 1 else set()
        hit_natural_flush = False

        for step in range(num_steps):
            mixed_qkv, a, b = _step_inputs(
                batch, h, hv, k, v, io_dtype, is_kda, seed=200 + step
            )
            force_now = step in force_flush_steps
            ff = torch.ones(batch, dtype=torch.int32) if force_now else None
            natural_flush = int(write_pos[0].item()) >= cache_len - 1
            if natural_flush:
                hit_natural_flush = True
            is_flush = natural_flush or force_now

            ref_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
            act_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)

            fused_linear_replayssm_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                scale,
                ref_state,
                ref_d,
                ref_k,
                ref_g,
                ref_out,
                indices,
                write_pos,
                force_flush=ff,
                use_qk_l2norm_in_kernel=True,
                is_kda=is_kda,
                impl=impl_ref,
            )
            fused_linear_replayssm_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                scale,
                act_state,
                act_d,
                act_k,
                act_g,
                act_out,
                indices,
                write_pos,
                force_flush=ff,
                use_qk_l2norm_in_kernel=True,
                is_kda=is_kda,
                impl=impl,
            )

            assert_accuracy(act_out, ref_out, standard, path=f"step={step}.out")
            if batch > 1:
                assert torch.all(act_out[-1] == 0)
            if is_flush:
                assert_accuracy(
                    act_state, ref_state, standard, path=f"step={step}.state"
                )
                write_pos.zero_()
            else:
                write_pos = (write_pos + 1) % cache_len
        if cache_len > 1:
            assert hit_natural_flush, "default test loop must exercise natural wrap flush"

    # Benchmark with cloned state and ring buffers so iterations remain identical.
    mixed_qkv, a, b = _step_inputs(batch, h, hv, k, v, io_dtype, is_kda, seed=999)
    perf_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
    perf_wp = torch.full((batch,), max(0, cache_len // 2), dtype=torch.int32)
    warmup, active = 5, 5
    buffers = None

    def executor():
        nonlocal buffers
        if buffers is None:
            buffers = iter(
                [
                    (
                        init_state.clone(),
                        d_init.clone(),
                        k_init.clone(),
                        g_init.clone(),
                    )
                    for _ in range(1 + warmup + active)
                ]
            )
        st, dc, kc, gc = next(buffers)
        return fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            scale,
            st,
            dc,
            kc,
            gc,
            perf_out,
            indices,
            perf_wp,
            use_qk_l2norm_in_kernel=True,
            is_kda=is_kda,
            impl=impl,
        )

    executor.func = fused_linear_replayssm_decode
    executor.impl = impl
    executor.impl_ref = impl_ref
    executor.accuracy_checked = accuracy_checked
    check_performance(
        executor,
        enable_perf=(shape in perf_shape and cache_len == 16),
        warmup=warmup,
        active=active,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("is_kda", [False, True], ids=["gdn", "kda"])
@pytest.mark.parametrize("lower_bound", [None, -5.0], ids=["unbounded", "lb-5"])
def test_mixed_dtype_strided_state_l32_nan_tail(is_kda, lower_bound):
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    if lower_bound is not None and not is_kda:
        pytest.skip("lower_bound is only applicable to KDA")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(fused_linear_replayssm_decode, impl, impl_ref)

    shape = (6, 4, 8, 128, 128)
    batch, h, hv, k, v = shape
    cache_len = 32
    scale = k**-0.5

    A_log, dt_bias, indices, base_state, d_init, k_init, g_init = generate_test_data(
        shape,
        cache_len,
        is_kda,
        state_dtype=torch.float32,
        ring_dtype=torch.bfloat16,
        dt_bias_dtype=torch.bfloat16,
        strided_state=True,
        seed=77,
    )
    ref_state = base_state.clone()
    act_pool = torch.zeros(batch * 2, hv, v, k, dtype=torch.float32)
    act_state = act_pool[::2]
    act_state.copy_(base_state)

    wp_vals = [0, 3, 15, 31, 7, 12]
    write_pos = torch.tensor(wp_vals, dtype=torch.int32)
    ff = torch.tensor([0, 1, 0, 0, 0, 0], dtype=torch.int32)

    # Fill uncommitted ring tail slots with NaN to verify exact cursor masking.
    d_init = torch.randn(batch, hv, cache_len, v, dtype=torch.bfloat16) * 0.1
    k_init = torch.randn(batch, h, cache_len, k, dtype=torch.bfloat16) * 0.1
    g_shape = (batch, hv, cache_len, k) if is_kda else (batch, hv, cache_len)
    g_init = -torch.rand(*g_shape, dtype=torch.float32) * 0.2
    for row, wp in enumerate(wp_vals):
        slot = int(indices[row].item())
        if slot >= 0 and wp < cache_len:
            d_init[slot, :, wp:] = float("nan")
            k_init[slot, :, wp:] = float("nan")
            g_init[slot, :, wp:] = float("nan")

    ref_d, act_d = d_init.clone(), d_init.clone()
    ref_k, act_k = k_init.clone(), k_init.clone()
    ref_g, act_g = g_init.clone(), g_init.clone()
    mixed_qkv, a, b = _step_inputs(
        batch, h, hv, k, v, torch.bfloat16, is_kda, seed=314
    )
    if is_kda:
        a = a.reshape(batch, hv * k)
        dt_bias = dt_bias.reshape(hv * k)
    ref_out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
    act_out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)

    fused_linear_replayssm_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        scale,
        ref_state,
        ref_d,
        ref_k,
        ref_g,
        ref_out,
        indices,
        write_pos,
        force_flush=ff,
        use_qk_l2norm_in_kernel=True,
        is_kda=is_kda,
        lower_bound=lower_bound,
        impl=impl_ref,
    )
    fused_linear_replayssm_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        scale,
        act_state,
        act_d,
        act_k,
        act_g,
        act_out,
        indices,
        write_pos,
        force_flush=ff,
        use_qk_l2norm_in_kernel=True,
        is_kda=is_kda,
        lower_bound=lower_bound,
        impl=impl,
    )

    std = _tol_for(torch.float32, torch.bfloat16)
    assert torch.isfinite(act_out).all()
    assert torch.all(act_out[-1] == 0)
    assert_accuracy(act_out, ref_out, std, path="nan_tail.out")
    for row in (1, 3):
        slot = int(indices[row].item())
        assert_accuracy(act_state[slot], ref_state[slot], std, path=f"row={row}.state")


@pytest.mark.extra_checks
@pytest.mark.parametrize("is_kda", [False, True], ids=["gdn", "kda"])
def test_npu_graph_capture_and_replay(is_kda):
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    impl, _ = get_test_impls()
    require_test_impl(fused_linear_replayssm_decode, impl)

    shape = (8, 4, 8, 128, 128)
    batch, h, hv, k, v = shape
    cache_len = 16
    A_log, dt_bias, indices, state, d_cache, k_cache, g_cache = generate_test_data(
        shape, cache_len, is_kda, state_dtype=torch.bfloat16, seed=123
    )
    mixed_qkv, a, b = _step_inputs(
        batch, h, hv, k, v, torch.bfloat16, is_kda, seed=456
    )
    out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
    write_pos = torch.full((batch,), 3, dtype=torch.int32)
    lower_bound = -5.0 if is_kda else None

    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k**-0.5,
            state,
            d_cache,
            k_cache,
            g_cache,
            out,
            indices,
            write_pos,
            use_qk_l2norm_in_kernel=True,
            is_kda=is_kda,
            lower_bound=lower_bound,
            impl=impl,
        )
    torch.npu.synchronize()
    with torch.npu.graph(graph, stream=stream):
        fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k**-0.5,
            state,
            d_cache,
            k_cache,
            g_cache,
            out,
            indices,
            write_pos,
            use_qk_l2norm_in_kernel=True,
            is_kda=is_kda,
            lower_bound=lower_bound,
            impl=impl,
        )
    graph.replay()
    torch.npu.synchronize()
    assert torch.isfinite(out).all()
    assert torch.all(out[-1] == 0)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "shape,cache_len,io_dtype",
    [
        pytest.param((4, 2, 4, 64, 64), 16, torch.float16, id="triton-fp16"),
        pytest.param((4, 2, 4, 96, 64), 8, torch.bfloat16, id="triton-k96"),
        pytest.param((2, 2, 4, 64, 64), 64, torch.bfloat16, id="triton-l64-stream"),
    ],
)
def test_triton_extended_shapes_and_dtypes(shape, cache_len, io_dtype):
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    require_test_impl(fused_linear_replayssm_decode, "triton")
    batch, h, hv, k, v = shape
    A_log, dt_bias, indices, ref_state, ref_d, ref_k, ref_g = generate_test_data(
        shape, cache_len, False, state_dtype=torch.float32, ring_dtype=io_dtype
    )
    act_state, act_d, act_k, act_g = (
        ref_state.clone(),
        ref_d.clone(),
        ref_k.clone(),
        ref_g.clone(),
    )
    mixed_qkv, a, b = _step_inputs(batch, h, hv, k, v, io_dtype, False, seed=88)
    write_pos = torch.zeros(batch, dtype=torch.int32)
    std = _tol_for(torch.float32, io_dtype)

    for step in range(4):
        ref_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
        act_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
        fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k**-0.5,
            ref_state,
            ref_d,
            ref_k,
            ref_g,
            ref_out,
            indices,
            write_pos,
            use_qk_l2norm_in_kernel=True,
            impl="torch_native",
        )
        fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k**-0.5,
            act_state,
            act_d,
            act_k,
            act_g,
            act_out,
            indices,
            write_pos,
            use_qk_l2norm_in_kernel=True,
            impl="triton",
        )
        assert_accuracy(act_out, ref_out, std, path=f"triton.step={step}")
        write_pos = (write_pos + 1) % cache_len


@pytest.mark.extra_checks
def test_ascendc_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    require_test_impl(fused_linear_replayssm_decode, "ascendc")

    def _make_kw(**over):
        batch, h, hv, k, v = over.pop("shape", (2, 2, 4, 64, 64))
        cache_len = over.pop("cache_len", 8)
        is_kda = over.pop("is_kda", False)
        state_dtype = over.pop("state_dtype", torch.bfloat16)
        ring_dtype = over.pop("ring_dtype", None)
        A_log, dt_bias, indices, state, d_c, k_c, g_c = generate_test_data(
            (batch, h, hv, k, v),
            cache_len,
            is_kda,
            state_dtype=state_dtype,
            ring_dtype=ring_dtype,
        )
        mixed_qkv, a, b = _step_inputs(
            batch, h, hv, k, v, torch.bfloat16, is_kda, seed=1
        )
        out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
        write_pos = torch.zeros(batch, dtype=torch.int32)
        kw = dict(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=k**-0.5,
            initial_state=state,
            d_cache=d_c,
            k_cache=k_c,
            g_cache=g_c,
            out=out,
            ssm_state_indices=indices,
            write_pos=write_pos,
            force_flush=None,
            is_kda=is_kda,
            lower_bound=None,
        )
        kw.update(over)
        return kw

    def _call(**overrides):
        fused_linear_replayssm_decode(**_make_kw(**overrides), impl="ascendc")

    with pytest.raises(RuntimeError, match="L<=32"):
        _call(cache_len=64)
    with pytest.raises(RuntimeError, match="K in"):
        _call(shape=(2, 2, 4, 96, 64))
    with pytest.raises(RuntimeError, match="lower_bound"):
        _call(is_kda=False, lower_bound=-5.0)
    with pytest.raises(RuntimeError, match="bfloat16 initial_state requires bfloat16"):
        _call(state_dtype=torch.bfloat16, ring_dtype=torch.float32)
    with pytest.raises(RuntimeError, match="int32"):
        _call(ssm_state_indices=torch.zeros(2, dtype=torch.int64))
    with pytest.raises(RuntimeError, match="d_cache shape"):
        _call(d_cache=torch.zeros(2, 4, 8, 32, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="g_cache shape"):
        _call(g_cache=torch.zeros(2, 4, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="out shape"):
        _call(out=torch.empty(2, 1, 4, 32, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="GDN a shape"):
        _call(a=torch.zeros(2, 8, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="GDN dt_bias shape"):
        _call(dt_bias=torch.zeros(8, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="length must equal B"):
        _call(write_pos=torch.zeros(3, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="same device"):
        _call(write_pos=torch.zeros(2, dtype=torch.int32, device="cpu"))


@pytest.mark.extra_checks
def test_auto_falls_back_to_triton_when_outside_ascendc_bounds():
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode
    from sgl_kernel_npu.operators.attention.fused_linear_replayssm_decode import (
        _can_use_ascendc,
    )

    require_test_impl(fused_linear_replayssm_decode, "auto")

    for shape, cache_len, dtype in (
        ((2, 2, 4, 64, 64), 64, torch.bfloat16),
        ((2, 2, 4, 64, 64), 8, torch.float16),
    ):
        batch, h, hv, k, v = shape
        A_log, dt_bias, indices, ref_state, ref_d, ref_k, ref_g = generate_test_data(
            shape, cache_len, False, state_dtype=dtype, ring_dtype=dtype
        )
        act_state, act_d, act_k, act_g = (
            ref_state.clone(),
            ref_d.clone(),
            ref_k.clone(),
            ref_g.clone(),
        )
        mixed_qkv, a, b = _step_inputs(batch, h, hv, k, v, dtype, False, seed=3)
        ref_out = torch.empty(batch, 1, hv, v, dtype=dtype)
        act_out = torch.empty(batch, 1, hv, v, dtype=dtype)
        write_pos = torch.zeros(batch, dtype=torch.int32)
        assert not _can_use_ascendc(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            act_state,
            act_d,
            act_k,
            act_g,
            act_out,
            indices,
            write_pos,
            None,
            is_kda=False,
            lower_bound=None,
        )
        fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k**-0.5,
            ref_state,
            ref_d,
            ref_k,
            ref_g,
            ref_out,
            indices,
            write_pos,
            use_qk_l2norm_in_kernel=True,
            impl="torch_native",
        )
        fused_linear_replayssm_decode(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k**-0.5,
            act_state,
            act_d,
            act_k,
            act_g,
            act_out,
            indices,
            write_pos,
            use_qk_l2norm_in_kernel=True,
            impl="auto",
        )
        std = _tol_for(dtype, dtype)
        assert_accuracy(act_out, ref_out, std, path=f"auto_fallback.L={cache_len}.{dtype}")


@pytest.mark.parametrize(
    "shape,is_kda",
    [
        pytest.param((16, 8, 24, 128, 128), False, id="gdn-no-l2norm"),
        pytest.param((16, 8, 8, 128, 128), True, id="kda-no-l2norm"),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_fused_linear_replayssm_decode_no_l2norm(shape, is_kda, state_dtype):
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    batch, h, hv, k, v = shape
    cache_len = 16
    scale = k**-0.5
    io_dtype = torch.bfloat16
    impl, impl_ref = get_test_impls()
    require_distinct_impls(fused_linear_replayssm_decode, impl, impl_ref)

    A_log, dt_bias, indices, init_state, d_init, k_init, g_init = generate_test_data(
        shape, cache_len, is_kda, state_dtype
    )
    std = _tol_for(state_dtype, state_dtype)
    ref_state, act_state = init_state.clone(), init_state.clone()
    ref_d, act_d = d_init.clone(), d_init.clone()
    ref_k, act_k = k_init.clone(), k_init.clone()
    ref_g, act_g = g_init.clone(), g_init.clone()
    # Populate a few non-flush steps and then verify both non-flush and natural flush.
    # Scale unnormalized Q/K down to unit-bounded norm so the delta-rule stays well-conditioned.
    qk_scale = 0.08
    for wp_val in (0, 1, 2, 3):
        mq, a, b = _step_inputs(batch, h, hv, k, v, io_dtype, is_kda, seed=300 + wp_val)
        mq = mq.clone()
        mq[:, : 2 * h * k] *= qk_scale
        wp = torch.full((batch,), wp_val, dtype=torch.int32)
        ref_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
        act_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
        fused_linear_replayssm_decode(
            mq, a, b, A_log, dt_bias, scale, ref_state, ref_d, ref_k, ref_g, ref_out,
            indices, wp, use_qk_l2norm_in_kernel=False, is_kda=is_kda, impl=impl_ref,
        )
        fused_linear_replayssm_decode(
            mq, a, b, A_log, dt_bias, scale, act_state, act_d, act_k, act_g, act_out,
            indices, wp, use_qk_l2norm_in_kernel=False, is_kda=is_kda, impl=impl,
        )
        assert_accuracy(act_out, ref_out, std, path=f"no_l2norm.wp={wp_val}.out")

    # Natural flush with wp=15 (populate remaining entries with small negative gates first).
    wp_flush = torch.full((batch,), cache_len - 1, dtype=torch.int32)
    mq, a, b = _step_inputs(batch, h, hv, k, v, io_dtype, is_kda, seed=350)
    mq = mq.clone()
    mq[:, : 2 * h * k] *= qk_scale
    ref_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
    act_out = torch.empty(batch, 1, hv, v, dtype=io_dtype)
    fused_linear_replayssm_decode(
        mq, a, b, A_log, dt_bias, scale, ref_state, ref_d, ref_k, ref_g, ref_out,
        indices, wp_flush, use_qk_l2norm_in_kernel=False, is_kda=is_kda, impl=impl_ref,
    )
    fused_linear_replayssm_decode(
        mq, a, b, A_log, dt_bias, scale, act_state, act_d, act_k, act_g, act_out,
        indices, wp_flush, use_qk_l2norm_in_kernel=False, is_kda=is_kda, impl=impl,
    )
    assert_accuracy(act_out, ref_out, std, path="no_l2norm.flush.out")
    assert_accuracy(act_state, ref_state, std, path="no_l2norm.flush.state")


@pytest.mark.extra_checks
def test_small_v_long_ring_and_cubemix_overflow_wp():
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    impl, impl_ref = get_test_impls()
    require_distinct_impls(fused_linear_replayssm_decode, impl, impl_ref)

    cases = [
        # Single-kernel GDN small V <= 16, long ring wp > 16.
        ((2, 2, 4, 128, 8), 32, 20, False, torch.bfloat16, torch.bfloat16),
        # CubeMix GDN curAlignV == 16 (V=24), long ring wp > 16.
        ((16, 8, 24, 128, 24), 32, 20, False, torch.bfloat16, torch.bfloat16),
        # CubeMix flush with wp >= L (kPad = 32 for L=16, kPad = 48 for L=32).
        ((16, 8, 24, 128, 128), 16, 16, True, torch.bfloat16, torch.bfloat16),
        ((16, 8, 24, 128, 128), 32, 32, True, torch.bfloat16, torch.bfloat16),
        # CubeMix mixed dtype (tk=8): FP32 state + BF16 ring (non-flush and natural flush).
        ((16, 8, 24, 128, 128), 16, 7, False, torch.float32, torch.bfloat16),
        ((16, 8, 24, 128, 128), 16, 15, True, torch.float32, torch.bfloat16),
    ]
    for shape, cache_len, wp_val, check_state, state_dtype, ring_dtype in cases:
        batch, h, hv, k, v = shape
        A_log, dt_bias, indices, ref_s, ref_d, ref_k, ref_g = generate_test_data(
            shape, cache_len, False, state_dtype, ring_dtype=ring_dtype, seed=77
        )
        torch.manual_seed(78)
        ref_d.normal_(0, 0.1)
        ref_k.normal_(0, 0.1)
        ref_g.uniform_(-0.2, 0.0)
        act_s, act_d, act_k, act_g = (
            ref_s.clone(),
            ref_d.clone(),
            ref_k.clone(),
            ref_g.clone(),
        )
        mq, a, b = _step_inputs(batch, h, hv, k, v, torch.bfloat16, False, seed=79)
        wp = torch.full((batch,), wp_val, dtype=torch.int32)
        ref_out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
        act_out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
        fused_linear_replayssm_decode(
            mq, a, b, A_log, dt_bias, k**-0.5, ref_s, ref_d, ref_k, ref_g, ref_out,
            indices, wp, use_qk_l2norm_in_kernel=True, is_kda=False, impl=impl_ref,
        )
        fused_linear_replayssm_decode(
            mq, a, b, A_log, dt_bias, k**-0.5, act_s, act_d, act_k, act_g, act_out,
            indices, wp, use_qk_l2norm_in_kernel=True, is_kda=False, impl=impl,
        )
        case_std = _tol_for(state_dtype, ring_dtype)
        tag = f"B={batch}.V={v}.L={cache_len}.wp={wp_val}.{state_dtype}.{ring_dtype}"
        assert_accuracy(act_out, ref_out, case_std, path=f"{tag}.out")
        if check_state:
            assert_accuracy(act_s, ref_s, case_std, path=f"{tag}.state")


@pytest.mark.extra_checks
@pytest.mark.parametrize("is_kda", [False, True], ids=["gdn", "kda"])
def test_triton_l1_negative_write_pos_preserves_state(is_kda):
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    shape = (2, 2, 4, 64, 64)
    batch, h, hv, k, v = shape
    std = _tol_for(torch.bfloat16, torch.bfloat16)
    A_log, dt_bias, indices, ref_s, ref_d, ref_k, ref_g = generate_test_data(
        shape, 1, is_kda, torch.bfloat16, seed=91
    )
    init_snapshot = ref_s.clone()
    mq, a, b = _step_inputs(batch, h, hv, k, v, torch.bfloat16, is_kda, seed=92)
    wp = torch.full((batch,), -1, dtype=torch.int32)
    ref_out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
    fused_linear_replayssm_decode(
        mq, a, b, A_log, dt_bias, k**-0.5, ref_s, ref_d, ref_k, ref_g, ref_out,
        indices, wp, use_qk_l2norm_in_kernel=True, is_kda=is_kda, impl="torch_native",
    )
    assert torch.equal(ref_s, init_snapshot)

    for backend in ("triton", "ascendc"):
        act_s, act_d, act_k, act_g = (
            init_snapshot.clone(),
            ref_d.clone(),
            ref_k.clone(),
            ref_g.clone(),
        )
        act_out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
        fused_linear_replayssm_decode(
            mq, a, b, A_log, dt_bias, k**-0.5, act_s, act_d, act_k, act_g, act_out,
            indices, wp, use_qk_l2norm_in_kernel=True, is_kda=is_kda, impl=backend,
        )
        assert_accuracy(act_out, ref_out, std, path=f"l1_neg_wp.{backend}.out")
        assert torch.equal(act_s, init_snapshot)


@pytest.mark.extra_checks
def test_noncontiguous_inplace_buffers_rejected():
    from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

    shape = (2, 2, 4, 64, 64)
    batch, h, hv, k, v = shape
    A_log, dt_bias, indices, state, d_c, k_c, g_c = generate_test_data(
        shape, 8, False, torch.bfloat16, seed=101
    )
    mq, a, b = _step_inputs(batch, h, hv, k, v, torch.bfloat16, False, seed=102)
    out = torch.empty(batch, 1, hv, v, dtype=torch.bfloat16)
    wp = torch.zeros(batch, dtype=torch.int32)

    bad_cases = {
        "d_cache": dict(
            d_cache=torch.zeros(batch, 8, hv, v, dtype=torch.bfloat16).transpose(1, 2)
        ),
        "k_cache": dict(
            k_cache=torch.zeros(batch, 8, h, k, dtype=torch.bfloat16).transpose(1, 2)
        ),
        "g_cache": dict(
            g_cache=torch.zeros(batch, 8, hv, dtype=torch.float32).transpose(1, 2)
        ),
        "out": dict(
            out=torch.empty(batch, 1, hv, v * 2, dtype=torch.bfloat16)[..., ::2]
        ),
        "initial_state": dict(
            initial_state=torch.zeros(batch, hv, k, v, dtype=torch.bfloat16).transpose(2, 3)
        ),
    }

    for name, override in bad_cases.items():
        base = dict(
            mixed_qkv=mq, a=a, b=b, A_log=A_log, dt_bias=dt_bias, scale=k**-0.5,
            initial_state=state, d_cache=d_c, k_cache=k_c, g_cache=g_c, out=out,
            ssm_state_indices=indices, write_pos=wp, is_kda=False,
        )
        base.update(override)
        for backend in ("triton", "auto"):
            with pytest.raises(ValueError, match="contiguous"):
                fused_linear_replayssm_decode(**base, impl=backend)
        with pytest.raises(RuntimeError, match="contiguous"):
            fused_linear_replayssm_decode(**base, impl="ascendc")
