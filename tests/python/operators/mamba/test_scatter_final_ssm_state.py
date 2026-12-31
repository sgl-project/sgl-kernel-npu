import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [
    (1, 4, 128, 128, False, torch.float32, torch.bfloat16),
    (8, 4, 128, 128, False, torch.float32, torch.bfloat16),
    (16, 8, 128, 128, False, torch.float32, torch.bfloat16),
]
exact = {
    str(dtype): AccuracyStandard(0, 0)
    for dtype in (torch.float32, torch.float16, torch.bfloat16)
}


def generate_data(
    num_sequences,
    num_heads,
    dim_v,
    dim_k,
    transposed,
    src_dtype,
    dst_dtype,
    *,
    pad_mode="none",
    strided_indices=False,
    pool_extra=4,
):
    torch.manual_seed(42)
    pool_size = max(num_sequences + pool_extra, 4)
    if transposed:
        backing = torch.randn(
            4, pool_size, num_heads, dim_k, dim_v, dtype=dst_dtype
        ).transpose(-1, -2)
        ssm_states = backing[2]
    else:
        backing = torch.randn(4, pool_size, num_heads, dim_v, dim_k, dtype=dst_dtype)
        ssm_states = backing[2]

    final_state = torch.randn(num_sequences, num_heads, dim_v, dim_k, dtype=src_dtype)
    index_dtype = torch.int64 if strided_indices else torch.int32
    if num_sequences == 0:
        source_indices = torch.empty((0,), dtype=index_dtype)
    else:
        source_indices = torch.randperm(pool_size)[:num_sequences].to(dtype=index_dtype)
        if pad_mode == "mixed":
            source_indices[::2] = -1
        elif pad_mode == "all":
            source_indices.fill_(-1)
        if strided_indices:
            source_indices = source_indices.repeat_interleave(2)[::2]
    return ssm_states, final_state, source_indices


@pytest.mark.parametrize(
    "num_sequences,num_heads,dim_v,dim_k,transposed,src_dtype,dst_dtype,pad_mode,strided_indices",
    [
        # GLM-5.3-Flash CP16/TP16 single-sequence extend state writeback (contiguous pool).
        pytest.param(
            1,
            4,
            128,
            128,
            False,
            torch.float32,
            torch.bfloat16,
            "none",
            False,
            id="glm53-flash-tp16-bs1",
        ),
        # GLM-5.3-Flash CP16/TP16 concurrent extend state writeback (bs=8, contiguous pool).
        pytest.param(
            8,
            4,
            128,
            128,
            False,
            torch.float32,
            torch.bfloat16,
            "none",
            False,
            id="glm53-flash-tp16-bs8",
        ),
        # Borrowed Kimi-Linear TP4 head/state dims (H=8, V=K=128) with synthetic N=16.
        pytest.param(
            16,
            8,
            128,
            128,
            False,
            torch.float32,
            torch.bfloat16,
            "none",
            False,
            id="kimi-linear-tp4-bs16",
        ),
        # Transposed (-1, -2) pool layout fallback with FP32 -> BF16 cast.
        pytest.param(
            4,
            8,
            128,
            128,
            True,
            torch.float32,
            torch.bfloat16,
            "none",
            False,
            id="transposed-fp32-to-bf16",
        ),
        # Edge case: mixed -1 padded slots with non-contiguous int64 indices, same dtype.
        pytest.param(
            6,
            4,
            128,
            128,
            True,
            torch.bfloat16,
            torch.bfloat16,
            "mixed",
            True,
            id="mixed-pad-strided-idx",
        ),
        # Edge case: non-power-of-two V/K dims, mixed -1 padding, FP32 -> FP16 cast.
        pytest.param(
            5,
            3,
            96,
            80,
            True,
            torch.float32,
            torch.float16,
            "mixed",
            False,
            id="non-pow2-transposed-fp32-to-fp16",
        ),
        # Edge case: contiguous non-multiple of 16384 (EVEN=False masked path) with heaviest fp32 -> fp32 tile.
        pytest.param(
            3,
            3,
            96,
            80,
            False,
            torch.float32,
            torch.float32,
            "mixed",
            False,
            id="non-pow2-contig-fp32-to-fp32",
        ),
    ],
)
def test_scatter_final_ssm_state(
    num_sequences,
    num_heads,
    dim_v,
    dim_k,
    transposed,
    src_dtype,
    dst_dtype,
    pad_mode,
    strided_indices,
):
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    args = generate_data(
        num_sequences,
        num_heads,
        dim_v,
        dim_k,
        transposed,
        src_dtype,
        dst_dtype,
        pad_mode=pad_mode,
        strided_indices=strided_indices,
    )
    executor = make_executor(scatter_final_ssm_state, args=args)
    if not get_skip_acc_check():
        impl, impl_ref = get_test_impls()
        require_distinct_impls(scatter_final_ssm_state, impl, impl_ref)
        ssm_states, final_state, source_indices = args
        stride = ssm_states.stride()
        data_ptr = ssm_states.data_ptr()
        before = ssm_states.clone()
        reference = ssm_states.clone()
        saved_inputs = (final_state.clone(), source_indices.clone())

        assert (
            scatter_final_ssm_state(
                reference, final_state, source_indices, impl=impl_ref
            )
            is reference
        )
        assert executor() is ssm_states
        assert ssm_states.data_ptr() == data_ptr
        assert ssm_states.stride() == stride
        assert_accuracy(ssm_states, reference, standard=exact)
        assert_accuracy((final_state, source_indices), saved_inputs, standard=exact)

        valid_slots = set(int(s) for s in source_indices.tolist() if int(s) >= 0)
        untouched_slots = [
            i for i in range(ssm_states.shape[0]) if i not in valid_slots
        ]
        if untouched_slots:
            assert_accuracy(
                ssm_states[untouched_slots],
                before[untouched_slots],
                standard=exact,
            )
        executor.accuracy_checked = True
    check_performance(
        executor,
        enable_perf=(
            (
                num_sequences,
                num_heads,
                dim_v,
                dim_k,
                transposed,
                src_dtype,
                dst_dtype,
            )
            in perf_shape
            and pad_mode == "none"
            and not strided_indices
        ),
    )


@pytest.mark.extra_checks
def test_empty_sequences():
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    args = generate_data(
        0, 4, 128, 128, True, torch.float32, torch.bfloat16, pad_mode="none"
    )
    ssm_states = args[0]
    before = ssm_states.clone()
    impl, _ = get_test_impls()
    assert scatter_final_ssm_state(*args, impl=impl) is ssm_states
    assert_accuracy(ssm_states, before, standard=exact)


@pytest.mark.extra_checks
def test_all_padded_sequences():
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    args = generate_data(
        4, 4, 128, 128, True, torch.float32, torch.bfloat16, pad_mode="all"
    )
    ssm_states = args[0]
    before = ssm_states.clone()
    impl, _ = get_test_impls()
    assert scatter_final_ssm_state(*args, impl=impl) is ssm_states
    assert_accuracy(ssm_states, before, standard=exact)


@pytest.mark.extra_checks
def test_invalid_inputs():
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    impl, _ = get_test_impls()
    ssm_states = torch.zeros(4, 4, 16, 16, dtype=torch.bfloat16)
    final_state = torch.zeros(2, 4, 16, 16, dtype=torch.float32)
    source_indices = torch.zeros(2, dtype=torch.int64)

    with pytest.raises(ValueError):
        scatter_final_ssm_state(ssm_states[0], final_state, source_indices, impl=impl)
    with pytest.raises(ValueError):
        scatter_final_ssm_state(
            ssm_states, final_state[:, :2], source_indices, impl=impl
        )
    with pytest.raises(ValueError):
        scatter_final_ssm_state(ssm_states, final_state, source_indices[:1], impl=impl)
    with pytest.raises(ValueError):
        scatter_final_ssm_state(
            ssm_states, final_state, source_indices.to(torch.float32), impl=impl
        )
    with pytest.raises(ValueError):
        scatter_final_ssm_state(
            ssm_states.to(torch.int32), final_state, source_indices, impl=impl
        )
    # NPU .to(torch.float64) silently downgrades to float32, so test float64 on CPU.
    with pytest.raises(ValueError, match="float16, bfloat16, or float32"):
        scatter_final_ssm_state(
            ssm_states.cpu(),
            torch.zeros((2, 4, 16, 16), dtype=torch.float64, device="cpu"),
            source_indices.cpu(),
            impl=impl,
        )
    if impl in ("auto", "triton"):
        with pytest.raises(ValueError, match="requires NPU tensors"):
            scatter_final_ssm_state(
                ssm_states.cpu(),
                final_state.cpu(),
                source_indices.cpu(),
                impl=impl,
            )


@pytest.mark.extra_checks
def test_scatter_final_ssm_state_graph():
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    impl, _ = get_test_impls()
    if impl not in ("auto", "triton"):
        pytest.skip("Graph replay is supported by the Triton implementation")

    ssm_states, final_state, source_indices = generate_data(
        2, 4, 128, 128, False, torch.float32, torch.bfloat16, pad_mode="none"
    )
    before = ssm_states.clone()

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        scatter_final_ssm_state(ssm_states, final_state, source_indices, impl=impl)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        scatter_final_ssm_state(ssm_states, final_state, source_indices, impl=impl)
    torch.npu.synchronize()

    for slots in ([1, -1], [-1, -1], [3, 0]):
        ssm_states.copy_(before)
        source_indices.copy_(torch.tensor(slots, dtype=source_indices.dtype))
        expected = before.clone()
        for seq_id, slot in enumerate(slots):
            if slot >= 0:
                expected[slot] = final_state[seq_id].to(dtype=expected.dtype)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        assert_accuracy(ssm_states, expected, standard=exact)


@pytest.mark.extra_checks
def test_large_batch_mixed_pad():
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    args = generate_data(
        24, 4, 64, 64, False, torch.float32, torch.bfloat16, pad_mode="mixed"
    )
    ssm_states, final_state, source_indices = args
    before = ssm_states.clone()
    reference = ssm_states.clone()
    impl, impl_ref = get_test_impls()
    require_distinct_impls(scatter_final_ssm_state, impl, impl_ref)

    scatter_final_ssm_state(reference, final_state, source_indices, impl=impl_ref)
    assert (
        scatter_final_ssm_state(ssm_states, final_state, source_indices, impl=impl)
        is ssm_states
    )
    assert_accuracy(ssm_states, reference, standard=exact)
    valid_slots = set(int(s) for s in source_indices.tolist() if int(s) >= 0)
    untouched = [i for i in range(ssm_states.shape[0]) if i not in valid_slots]
    assert_accuracy(ssm_states[untouched], before[untouched], standard=exact)


@pytest.mark.extra_checks
def test_generic_strided_fallback():
    from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

    torch.manual_seed(42)
    # Non-unit K stride with dim_k=256 exercises generic fallback K-tiling.
    backing = torch.randn(8, 4, 32, 512, dtype=torch.bfloat16)
    ssm_states = backing[:, :, :, ::2]
    final_state = torch.randn(6, 4, 32, 256, dtype=torch.float32)
    source_indices = torch.tensor([5, -1, 1, -1, 7, 2], dtype=torch.int64)
    before = backing.clone()
    ref_backing = backing.clone()
    ref_ssm = ref_backing[:, :, :, ::2]
    impl, impl_ref = get_test_impls()
    require_distinct_impls(scatter_final_ssm_state, impl, impl_ref)

    scatter_final_ssm_state(ref_ssm, final_state, source_indices, impl=impl_ref)
    assert (
        scatter_final_ssm_state(ssm_states, final_state, source_indices, impl=impl)
        is ssm_states
    )
    assert_accuracy(backing, ref_backing, standard=exact)
    # Odd columns in backing must stay completely untouched.
    assert_accuracy(backing[:, :, :, 1::2], before[:, :, :, 1::2], standard=exact)
