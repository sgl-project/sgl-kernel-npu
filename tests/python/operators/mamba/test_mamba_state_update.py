import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(18, 100, 4, 4, 64, 64, 50)]
exact = {"torch.bfloat16": AccuracyStandard(0, 0)}


def generate_move_data(shape, transposed, dtype=torch.bfloat16):
    layers, pool, steps, heads, vdim, kdim, valid = shape
    torch.manual_seed(42)
    src = torch.randn(layers, pool, steps, heads, vdim, kdim, dtype=dtype)
    dst = torch.randn(
        layers,
        pool,
        heads,
        kdim if transposed else vdim,
        vdim if transposed else kdim,
        dtype=dtype,
    )
    if transposed:
        dst = dst.transpose(-1, -2)
    indices = torch.randperm(pool)[:valid].to(torch.int32)
    source = torch.arange(valid, dtype=torch.int32)
    last = torch.arange(valid, dtype=torch.int32) % steps
    return dst, src, indices, source, last


def _assert_state_accuracy(actual, expected):
    actual, expected = actual.detach(), expected.detach()
    max_error = (expected - actual).flatten().abs().max().item()
    if max_error <= 1e-6:
        return
    error = (expected - actual).flatten().square().mean().sqrt().item()
    base = expected.flatten().square().mean().sqrt().item()
    ratio = error / (base + 1e-8)
    assert_accuracy(ratio < 1e-3, True, path=f"relative RMS error {ratio:.6g} < 1e-3")


def _check_inplace(operator, args, monitor, *, kwargs=None, exact_output=False):
    impl, impl_ref = get_test_impls()
    kw = dict(kwargs or {})
    executor = make_executor(operator, args=args, kwargs=kw)
    if not get_skip_acc_check():
        require_distinct_impls(operator, impl, impl_ref)
        reference = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in args)
        operator(*reference, **kw, impl=impl_ref)
        actual = executor()
        if exact_output:
            assert_accuracy(args[0], reference[0], standard=exact)
        else:
            _assert_state_accuracy(args[0], reference[0])
        assert actual.data_ptr() == args[0].data_ptr()
        assert actual.stride() == args[0].stride()
        assert_accuracy(args[1:], reference[1:], standard=exact)
        executor.accuracy_checked = True
    # An empty batch launches no kernels and produces no profiler trace.
    if monitor is not None:
        check_performance(executor, enable_perf=monitor)


@pytest.mark.parametrize(
    "shape,kda,transposed",
    [
        ((36, 229, 4, 8, 128, 128, 180), False, False),
        ((18, 100, 4, 4, 64, 64, 50), False, False),
        ((36, 229, 4, 8, 128, 128, 229), False, False),
        ((18, 100, 4, 4, 64, 64, 100), False, False),
        pytest.param(
            (20, 6, 4, 8, 128, 128, 4), True, True, id="kimi-linear-48b-a3b-tp4-state"
        ),
    ],
)
def test_move_cache(shape, kda, transposed):
    from sgl_kernel_npu.operators.mamba import (
        move_intermediate_cache,
        move_intermediate_cache_kda,
    )

    # GDN and KDA verification copy layer states; KDA preserves logical V/K strides.
    op = move_intermediate_cache_kda if kda else move_intermediate_cache
    _check_inplace(op, generate_move_data(shape, transposed), shape in perf_shape)


@pytest.mark.parametrize(
    "shape,dtype,first_step",
    [
        pytest.param((30, 2, 4, 16, 128, 128, 1), torch.bfloat16, 2, id="one-request"),
        pytest.param((18, 5, 4, 4, 64, 64, 4), torch.bfloat16, 2, id="small-batch"),
        pytest.param(
            (18, 66, 4, 4, 64, 64, 64),
            torch.bfloat16,
            None,
            marks=pytest.mark.extra_checks,
            id="batch64-bf16",
        ),
        pytest.param(
            (18, 66, 4, 4, 64, 64, 64),
            torch.float32,
            None,
            marks=pytest.mark.extra_checks,
            id="batch64-fp32",
        ),
        pytest.param(
            (37, 4, 3, 3, 64, 64, 3),
            torch.float32,
            -1,
            marks=pytest.mark.extra_checks,
            id="uneven-layers-mixed-steps",
        ),
        pytest.param(
            (2, 2, 2, 4, 64, 64, 1),
            torch.bfloat16,
            -1,
            marks=pytest.mark.extra_checks,
            id="skip-only-request",
        ),
        pytest.param(
            (3, 1, 2, 4, 64, 64, 0),
            torch.bfloat16,
            None,
            marks=pytest.mark.extra_checks,
            id="empty-batch",
        ),
    ],
)
def test_layer_parallel_writeback(shape, dtype, first_step):
    from sgl_kernel_npu.operators.mamba import move_intermediate_cache

    dst, src, dst_idx, src_idx, last = generate_move_data(shape, False, dtype)
    if first_step is not None:
        last[0] = first_step
    executor = check_accuracy(
        move_intermediate_cache,
        kwargs={
            "ssm_states": dst,
            "intermediate_state_cache": src,
            "dst_indices_tensor": dst_idx.long(),
            "src_indices_tensor": src_idx.long(),
            "last_steps_tensor": last.long(),
        },
        mutable_kwargs=("ssm_states",),
        standard={str(dtype): AccuracyStandard(0, 0)},
    )
    assert executor() is dst
    check_performance(executor, enable_perf=first_step != -1 and shape[-1] > 0)


def generate_rollback_data(shape, transposed):
    layers, pool, dims, draft, requests = shape
    window = 3 + draft - 1
    torch.manual_seed(42)
    storage = torch.randn(
        layers,
        pool,
        dims if transposed else window,
        window if transposed else dims,
        dtype=torch.bfloat16,
    )
    states = storage.transpose(-1, -2) if transposed else storage
    indices = torch.randperm(pool)[:requests].to(torch.int32)
    steps = torch.linspace(-1, draft - 1, requests).to(torch.int32)
    if transposed:
        values = torch.arange(storage.numel(), dtype=torch.int64).reshape(storage.shape)
        storage.copy_((values % 2048).to(storage.dtype))
        indices = torch.tensor([0, 2, 4], dtype=torch.int32)
        steps = torch.tensor([0, 2, 3], dtype=torch.int32)
    return states, indices, steps, draft


@pytest.mark.parametrize(
    "shape,transposed",
    [
        ((32, 32, 2048, 3, 3), False),
        ((16, 16, 1024, 3, 2), False),
        ((32, 32, 2048, 4, 4), False),
        ((16, 16, 1024, 4, 1), False),
        pytest.param((2, 5, 64, 4, 3), True, id="noncontiguous-zero-shift"),
    ],
)
def test_rollback(shape, transposed):
    from sgl_kernel_npu.operators.mamba import conv_state_rollback

    _check_inplace(
        conv_state_rollback,
        generate_rollback_data(shape, transposed),
        shape == (32, 32, 2048, 4, 4),
        exact_output=transposed,
    )


def generate_different_pool_data(vdim, physical):
    layers, source_pool, steps, heads, kdim = (
        2,
        4 if physical else 5,
        3 if physical else 4,
        2,
        16,
    )
    values = torch.arange(
        layers * source_pool * steps * heads * vdim * kdim, dtype=torch.int64
    )
    source = (
        (values % 2048)
        .to(torch.bfloat16)
        .reshape(layers, source_pool, steps, heads, vdim, kdim)
    )
    if physical:
        destination = torch.full(
            (layers, source_pool + 2, heads, kdim, vdim), -7, dtype=torch.bfloat16
        ).transpose(-1, -2)
        dst, src, last = [0, 3, 5], [1, 2, 3], [2, -1, 0]
    else:
        destination = torch.full(
            (layers, source_pool + 2, heads, vdim, kdim), -1, dtype=torch.bfloat16
        )
        dst, src, last = [1, 4, 6], [0, 2, 4], [0, steps - 1, 1]
    return (
        destination,
        source,
        torch.tensor(dst, dtype=torch.int32),
        torch.tensor(src, dtype=torch.int32),
        torch.tensor(last, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "vdim,physical", [(65, False), (128, False), (129, False), (128, True)]
)
def test_different_pool_extents(vdim, physical):
    from sgl_kernel_npu.operators.mamba import move_intermediate_cache

    _check_inplace(
        move_intermediate_cache,
        generate_different_pool_data(vdim, physical),
        False,
        exact_output=True,
    )


# Kimi K3.1: 69 layers, TP=16 (6 heads of dim 128), 4 draft tokens.
@pytest.mark.parametrize("batch", [1, 8, 32], ids=["batch-1", "batch-8", "batch-32"])
def test_kimi_k31_move_cache(batch):
    from sgl_kernel_npu.operators.mamba import move_intermediate_cache_kda

    args = generate_move_data(
        (69, batch + 3, 4, 6, 128, 128, batch), transposed=True, dtype=torch.float32
    )
    _check_inplace(move_intermediate_cache_kda, args, False)


@pytest.mark.parametrize("batch", [1, 8, 32], ids=["batch-1", "batch-8", "batch-32"])
def test_kimi_k31_conv_state_rollback(batch):
    from sgl_kernel_npu.operators.mamba import conv_state_rollback

    args = generate_rollback_data((69, batch + 3, 2304, 4, batch), transposed=False)
    if batch == 1:
        # The generator selects step -1 for one request; exercise a real rollback.
        args[2].zero_()
    _check_inplace(conv_state_rollback, args, False)


@pytest.mark.parametrize(
    "batch,pattern",
    [
        pytest.param(2, "mixed", id="mixed-step-batch-2"),
        pytest.param(8, "mixed", id="mixed-step-batch-8"),
        pytest.param(32, "mixed", id="mixed-step-batch-32"),
        pytest.param(1, "all_skip", id="all-negative-step-batch-1"),
        pytest.param(8, "all_skip", id="all-negative-step-batch-8"),
        pytest.param(32, "all_skip", id="all-negative-step-batch-32"),
    ],
)
def test_kimi_k31_move_cache_skipped_steps(batch, pattern):
    from sgl_kernel_npu.operators.mamba import move_intermediate_cache_kda

    args = generate_move_data(
        (69, batch + 3, 4, 6, 128, 128, batch), transposed=True, dtype=torch.float32
    )
    state, _, destinations, _, steps = args
    if pattern == "all_skip":
        steps.fill_(-1)
    else:
        # Valid requests cycle through all four steps; alternate requests skip.
        steps.copy_((torch.arange(batch, device=steps.device) // 2) % 4)
        steps[1::2] = -1
    if not get_skip_acc_check():
        skipped_slots = destinations[steps < 0].to(torch.int64)
        skipped_before = state.index_select(1, skipped_slots)
    _check_inplace(move_intermediate_cache_kda, args, False)
    if not get_skip_acc_check():
        # Check skipped slots across every layer against their initial values.
        torch.testing.assert_close(
            state.index_select(1, skipped_slots), skipped_before, atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "shape,active_tail",
    [
        pytest.param((48, 40, 10240, 4, 32), 3, id="qwen38-27b-mtp-bs32-tail3"),
        pytest.param((48, 40, 10240, 8, 32), 3, id="qwen38-27b-dspark-bs32-tail3"),
        pytest.param((48, 40, 10240, 8, 8), None, id="qwen38-27b-dspark-bs8-full"),
        pytest.param((24, 40, 8192, 4, 32), 3, id="qwen35-9b-mtp-bs32-tail3"),
        pytest.param((4, 12, 1025, 6, 5), 3, id="edge-unaligned-dims-tail3"),
    ],
)
def test_conv_state_rollback_tiled_and_active_tail(shape, active_tail):
    from sgl_kernel_npu.operators.mamba import conv_state_rollback

    args = generate_rollback_data(shape, transposed=False)
    monitor = shape == (48, 40, 10240, 8, 32) and active_tail == 3
    _check_inplace(
        conv_state_rollback,
        args,
        monitor,
        kwargs={"active_tail": active_tail},
        exact_output=True,
    )


def generate_copy_tracked_data(
    layers, pool, win, dims, batch, pattern, noncontig=False
):
    torch.manual_seed(101)
    storage = torch.randn(layers, pool, win, dims, dtype=torch.bfloat16)
    states = storage.transpose(-1, -2) if noncontig else storage
    perm = torch.randperm(pool)
    src = perm[:batch].to(torch.int64)
    dst = perm[batch : 2 * batch].to(torch.int64)
    if pattern == "all_skip":
        steps = torch.full((batch,), -1, dtype=torch.int64)
    elif pattern == "self_and_mixed":
        steps = torch.arange(batch, dtype=torch.int64) % 4
        steps[1::2] = -1
        if batch >= 3:
            dst[0] = src[0]  # self-copy must be a no-op
            dst[2] = -1  # negative dst must be skipped
    else:
        steps = torch.arange(batch, dtype=torch.int64) % 4
        steps[::3] = -1
    return states, src, dst, steps


@pytest.mark.parametrize(
    "layers,pool,win,dims,batch,pattern,noncontig",
    [
        pytest.param(48, 72, 10, 10240, 32, "mixed", False, id="qwen38-27b-bs32-mixed"),
        pytest.param(
            48, 72, 10, 10240, 32, "all_skip", False, id="qwen38-27b-bs32-skip"
        ),
        pytest.param(24, 48, 6, 8192, 16, "self_and_mixed", False, id="qwen35-9b-bs16"),
        pytest.param(4, 16, 6, 1025, 5, "mixed", False, id="edge-unaligned-dims"),
        pytest.param(2, 12, 6, 128, 4, "mixed", True, id="edge-noncontiguous"),
    ],
)
def test_copy_tracked_conv_states(layers, pool, win, dims, batch, pattern, noncontig):
    from sgl_kernel_npu.operators.mamba import copy_tracked_conv_states

    args = generate_copy_tracked_data(
        layers, pool, win, dims, batch, pattern, noncontig=noncontig
    )
    monitor = layers == 48 and batch == 32 and pattern == "mixed"
    _check_inplace(copy_tracked_conv_states, args, monitor, exact_output=True)


@pytest.mark.parametrize(
    "shape,dtype,pattern,idx_dtypes",
    [
        pytest.param(
            (30, 8, 4, 16, 128, 128, 1),
            torch.float32,
            "same_step",
            (torch.int64, torch.int64),
            id="bs1-same-step-fp32",
        ),
        pytest.param(
            (18, 60, 4, 4, 64, 64, 26),
            torch.bfloat16,
            "mixed_steps_and_skip",
            (torch.int32, torch.int64),
            id="bs26-mixed-int32-int64-bf16",
        ),
        pytest.param(
            (4, 20, 4, 3, 48, 48, 6),
            torch.float32,
            "alias_same_dst_diff_step",
            (torch.int64, torch.int32),
            id="unaligned-alias-write-order",
        ),
        pytest.param(
            (2, 620, 4, 2, 32, 32, 300),
            torch.bfloat16,
            "mixed_steps_and_skip",
            (torch.int64, torch.int64),
            id="gt256-requests",
        ),
        pytest.param(
            (3, 4, 4, 2, 32, 32, 0),
            torch.bfloat16,
            "same_step",
            (torch.int64, torch.int64),
            id="empty-batch",
        ),
    ],
)
def test_move_intermediate_cache_dual_track(shape, dtype, pattern, idx_dtypes):
    from sgl_kernel_npu.operators.mamba import move_intermediate_cache

    assert getattr(move_intermediate_cache, "supports_dual_track", False)
    layers, pool, steps, heads, vdim, kdim, batch = shape
    torch.manual_seed(77)
    src = torch.randn(layers, max(batch, 1), steps, heads, vdim, kdim, dtype=dtype)
    dst = torch.randn(layers, pool, heads, vdim, kdim, dtype=dtype)
    perm = torch.randperm(pool)
    dst_idx = perm[:batch].to(idx_dtypes[0])
    trk_idx = perm[batch : 2 * batch].to(idx_dtypes[1])
    src_idx = torch.arange(batch, dtype=idx_dtypes[0])

    if pattern == "same_step":
        last_steps = torch.full((batch,), 2, dtype=idx_dtypes[0])
        trk_steps = torch.full((batch,), 2, dtype=idx_dtypes[1])
    elif pattern == "alias_same_dst_diff_step":
        # Same slot written by both dst and track with different steps: track wins.
        trk_idx = dst_idx.to(idx_dtypes[1]).clone()
        last_steps = torch.full((batch,), 1, dtype=idx_dtypes[0])
        trk_steps = torch.full((batch,), 3, dtype=idx_dtypes[1])
        if batch >= 2:
            trk_steps[0] = -1  # track skipped -> last_step write survives
            last_steps[1] = -1  # dst skipped -> track write survives
    else:
        last_steps = (torch.arange(batch) % steps).to(idx_dtypes[0])
        trk_steps = (torch.arange(batch) % steps).to(idx_dtypes[1])
        if batch >= 4:
            trk_steps[1::4] = (last_steps[1::4] + 1) % steps
            trk_steps[2::4] = -1
            last_steps[3::4] = -1
            trk_steps[3::4] = -1

    _check_inplace(
        move_intermediate_cache,
        (dst, src, dst_idx, src_idx, last_steps),
        monitor=(batch == 26) if batch else None,
        kwargs={
            "track_indices_tensor": trk_idx,
            "track_steps_tensor": trk_steps,
        },
        exact_output=True,
    )


def test_move_intermediate_cache_dual_track_validation_and_graph():
    from sgl_kernel_npu.operators.mamba import move_intermediate_cache

    src = torch.randn(2, 4, 4, 4, 32, 32, dtype=torch.float32)
    dst = torch.zeros(2, 10, 4, 32, 32, dtype=torch.float32)
    dst_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    trk_idx = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
    src_idx = torch.arange(4, dtype=torch.int64)
    last_steps = torch.tensor([2, 1, -1, 3], dtype=torch.int64)
    trk_steps = torch.tensor([2, 0, 1, -1], dtype=torch.int64)

    with pytest.raises(ValueError, match="both be provided"):
        move_intermediate_cache(
            dst, src, dst_idx, src_idx, last_steps, track_indices_tensor=trk_idx
        )

    # Verify NPUGraph capture and replay with updated indices/steps.
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        move_intermediate_cache(
            dst,
            src,
            dst_idx,
            src_idx,
            last_steps,
            track_indices_tensor=trk_idx,
            track_steps_tensor=trk_steps,
        )
    dst.zero_()
    last_steps.copy_(torch.tensor([3, 2, 1, -1], dtype=torch.int64))
    trk_steps.copy_(torch.tensor([3, -1, 0, 2], dtype=torch.int64))
    g.replay()
    torch.npu.synchronize()

    ref = torch.zeros_like(dst)
    move_intermediate_cache(
        ref,
        src,
        dst_idx,
        src_idx,
        last_steps,
        track_indices_tensor=trk_idx,
        track_steps_tensor=trk_steps,
        impl="torch_native",
    )
    torch.testing.assert_close(dst, ref, rtol=0, atol=0)
