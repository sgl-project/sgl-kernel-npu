from itertools import product

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# (nheads, ngroups, head_dim P, dstate N) per model / TP degree, from the
# Nemotron 3 Nano 4B and Super 120B A12B configs.
DIMS = {
    "nano_tp1": (96, 8, 80, 128),
    "nano_tp2": (48, 4, 80, 128),
    "super_tp1": (128, 8, 64, 128),
    "super_tp2": (64, 4, 64, 128),
    "super_tp8": (16, 1, 64, 128),
}

BF16 = torch.bfloat16
FP32 = torch.float32

# Default profiler cases: decode and MTP verify on the Super TP2 rank shape.
PERF_CASES = [
    ("super_tp2", 8, 1, torch.float32),
    ("super_tp2", 8, 4, torch.float32),
]


def make_case(
    dims_key,
    bsz,
    T,
    state_dtype,
    *,
    seed=42,
    pad_rows=0,
    with_z=False,
    tie_dt=True,
    pool_scale=3,
    separate_cache_rows=False,
):
    """Build one SSU invocation on a sparse, permuted slot pool.

    The pool is intentionally larger than the batch (protected slots that no
    row addresses), the slot map is reordered, A/dt/dt_bias/D are the
    zero-stride expanded views the Nemotron mixer passes, and the input data
    is fixed by the seed so the same inputs can be replayed under a different
    slot layout.
    """
    H, G, P, N = DIMS[dims_key]
    torch.manual_seed(seed)
    S = bsz * pool_scale + 5

    state = torch.randn(S, H, P, N, dtype=state_dtype, device="npu")
    x = torch.randn(bsz, T, H, P, dtype=BF16, device="npu")
    if tie_dt:
        # dt shared across the head width, like dt_d.expand(-1, -1, head_dim)
        dt = torch.randn(bsz, T, H, dtype=FP32, device="npu")[:, :, :, None].expand(
            -1, -1, -1, P
        )
    else:
        dt = torch.randn(bsz, T, H, P, dtype=FP32, device="npu")
    A = (-torch.rand(H, dtype=FP32, device="npu"))[:, None, None].expand(H, P, N)
    B = torch.randn(bsz, T, G, N, dtype=BF16, device="npu")
    C = torch.randn(bsz, T, G, N, dtype=BF16, device="npu")
    D = torch.randn(H, dtype=FP32, device="npu")[:, None].expand(H, P)
    dt_bias = torch.randn(H, dtype=FP32, device="npu")[:, None].expand(H, P)
    z = torch.randn(bsz, T, H, P, dtype=BF16, device="npu") if with_z else None
    out = torch.empty(bsz, T, H, P, dtype=BF16, device="npu")

    perm = torch.randperm(S, device="npu")
    indices = perm[:bsz].clone()
    if pad_rows:
        indices[:pad_rows] = -1

    cache_rows = None
    if separate_cache_rows:
        # MTP: pool rows decoupled from the persistent slot map.
        cache_rows = torch.arange(bsz, dtype=torch.int32, device="npu")

    return dict(
        dims_key=dims_key,
        bsz=bsz,
        T=T,
        state=state,
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=indices.to(torch.int32),
        out=out,
        cache_rows=cache_rows,
    )


def clone_inputs(kwargs):
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in kwargs.items()
    }


def state_standard(dtype):
    if dtype == FP32:
        # FP32 device arithmetic on both sides; exp/softplus ULP drift only.
        return {"torch.float32": AccuracyStandard(2e-4, 2e-4)}
    # BF16 state: single-step rounding is deterministic on both sides; the
    # multi-step accumulate adds one BF16 rounding per snapshot.
    return {"torch.bfloat16": AccuracyStandard(5e-2, 5e-2)}


def operator_kwargs(case, *, with_cache=False):
    """Public-operator kwargs for a case (drops the bookkeeping keys)."""
    H, G, P, N = DIMS[case["dims_key"]]
    bsz, T = case["bsz"], case["x"].shape[1]
    pool = None
    if with_cache:
        # Pool rows follow the addressing mode: decoupled cache rows when
        # provided, else the persistent slot map (the pool is sized like
        # SGLang's intermediate cache, one row per slot).
        pool_slots = bsz if case["cache_rows"] is not None else case["state"].shape[0]
        pool = torch.zeros(
            pool_slots, T, H, P, N, dtype=case["state"].dtype, device="npu"
        )
    return dict(
        state=case["state"],
        x=case["x"],
        dt=case["dt"],
        A=case["A"],
        B=case["B"],
        C=case["C"],
        D=case["D"],
        z=case["z"],
        dt_bias=case["dt_bias"],
        dt_softplus=case["dt_softplus"],
        state_batch_indices=case["state_batch_indices"],
        out=case["out"],
        disable_state_update=with_cache,
        intermediate_states_buffer=pool,
        cache_steps=T if with_cache else None,
        intermediate_state_indices=case["cache_rows"],
    )


def assert_pool_untouched(actual_state, ref_state, touched_rows):
    """Slots no row addresses must stay bit-identical."""
    mask = torch.ones(actual_state.shape[0], dtype=torch.bool, device="npu")
    mask[touched_rows] = False
    if mask.any():
        assert torch.equal(
            actual_state[mask], ref_state[mask]
        ), "protected slots must not be written"


def _decode_cases():
    core = {
        (1, "nano_tp1", FP32, False),
        (2, "nano_tp2", BF16, True),
        (3, "super_tp1", FP32, True),
        (4, "super_tp2", BF16, False),
        (8, "super_tp8", FP32, False),
        (8, "super_tp2", FP32, True),
    }
    for case in product(
        (1, 2, 3, 4, 8),
        ("nano_tp1", "nano_tp2", "super_tp1", "super_tp2", "super_tp8"),
        (FP32, BF16),
        (False, True),
    ):
        yield pytest.param(
            *case, marks=() if case in core else pytest.mark.extra_checks
        )


@pytest.mark.parametrize("bsz,dims_key,state_dtype,with_z", list(_decode_cases()))
def test_decode(bsz, dims_key, state_dtype, with_z):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    case = make_case(dims_key, bsz, 1, state_dtype, with_z=with_z)
    reference = clone_inputs(case)
    selective_state_update(**operator_kwargs(reference), impl=impl_ref)
    executor = make_executor(
        selective_state_update, kwargs=operator_kwargs(case), impl=impl
    )
    executor()
    assert_accuracy(case["out"], reference["out"])
    assert_accuracy(
        case["state"], reference["state"], standard=state_standard(state_dtype)
    )
    # Sparse + reordered slots: untouched physical slots are bit-identical.
    assert_pool_untouched(
        case["state"], reference["state"], reference["state_batch_indices"]
    )


@pytest.mark.parametrize(
    "dims_key", [pytest.param("nano_tp1", marks=pytest.mark.extra_checks), "super_tp2"]
)
@pytest.mark.parametrize(
    "state_dtype", [FP32, pytest.param(BF16, marks=pytest.mark.extra_checks)]
)
def test_decode_dense_dt(dims_key, state_dtype):
    """Non-zero-stride dt/A takes the full (dim, dstate) dA path."""
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    case = make_case(dims_key, 4, 1, state_dtype, tie_dt=False)
    reference = clone_inputs(case)
    selective_state_update(**operator_kwargs(reference), impl=impl_ref)
    executor = make_executor(
        selective_state_update, kwargs=operator_kwargs(case), impl=impl
    )
    executor()
    assert_accuracy(case["out"], reference["out"])
    assert_accuracy(
        case["state"], reference["state"], standard=state_standard(state_dtype)
    )


@pytest.mark.parametrize(
    "dims_key", [pytest.param("nano_tp1", marks=pytest.mark.extra_checks), "super_tp2"]
)
@pytest.mark.parametrize(
    "state_dtype", [FP32, pytest.param(BF16, marks=pytest.mark.extra_checks)]
)
def test_graph_padding(dims_key, state_dtype):
    """pad_slot_id rows never touch the pool; valid rows stay correct."""
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    bsz = 4
    case = make_case(dims_key, bsz, 1, state_dtype, pad_rows=2, pool_scale=4, seed=7)
    reference = clone_inputs(case)
    selective_state_update(**operator_kwargs(reference), impl=impl_ref)
    executor = make_executor(
        selective_state_update, kwargs=operator_kwargs(case), impl=impl
    )
    executor()

    valid = case["state_batch_indices"] >= 0
    # Full pool must stay elementwise identical except for valid slots.
    assert_pool_untouched(
        case["state"], reference["state"], case["state_batch_indices"][valid]
    )
    assert_accuracy(
        case["state"], reference["state"], standard=state_standard(state_dtype)
    )
    # Padding computes output from zero state, without updating a pool slot.
    assert_accuracy(case["out"], reference["out"])


@pytest.mark.parametrize("T", [pytest.param(2, marks=pytest.mark.extra_checks), 4])
@pytest.mark.parametrize(
    "dims_key", [pytest.param("nano_tp1", marks=pytest.mark.extra_checks), "super_tp2"]
)
@pytest.mark.parametrize(
    "state_dtype", [FP32, pytest.param(BF16, marks=pytest.mark.extra_checks)]
)
def test_mtp_verify(T, dims_key, state_dtype):
    """disable_state_update keeps the pool intact; per-step snapshots land in
    the intermediate pool under decoupled rows."""
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    bsz = 3
    case = make_case(dims_key, bsz, T, state_dtype, separate_cache_rows=True, seed=11)
    state_before = case["state"].clone()
    reference = clone_inputs(case)
    ref_kwargs = operator_kwargs(reference, with_cache=True)
    selective_state_update(**ref_kwargs, impl=impl_ref)
    kwargs = operator_kwargs(case, with_cache=True)
    executor = make_executor(
        selective_state_update,
        kwargs=kwargs,
        impl=impl,
    )
    executor()

    # Persistent state: elementwise invariant.
    assert torch.equal(
        case["state"], state_before
    ), "disable_state_update must not touch the persistent pool"
    assert torch.equal(reference["state"], state_before)
    assert_accuracy(case["out"], reference["out"])
    ref_pool = ref_kwargs["intermediate_states_buffer"]
    pool = kwargs["intermediate_states_buffer"]
    assert_accuracy(pool, ref_pool, standard=state_standard(state_dtype))


@pytest.mark.parametrize("T", [pytest.param(2, marks=pytest.mark.extra_checks), 4])
@pytest.mark.parametrize("dims_key", ["super_tp2"])
def test_mtp_commit_and_next_decode(T, dims_key):
    """verify -> move_intermediate_cache -> next decode, against the same
    implementation pair running the identical sequence. Covers no-valid-step
    (-1), partial and full commit."""
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import (
        move_intermediate_cache,
        selective_state_update,
    )

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    H, G, P, N = DIMS[dims_key]
    bsz = 3
    for last_step in (-1, T // 2 - 1, T - 1):
        next_inputs = None
        for impl_name in (impl_ref, impl):
            case = make_case(dims_key, bsz, T, FP32, separate_cache_rows=True, seed=13)
            if next_inputs is None:
                next_inputs = {
                    "x": torch.randn(bsz, 1, H, P, dtype=BF16, device="npu"),
                    "dt": torch.randn(bsz, 1, H, dtype=FP32, device="npu")[
                        :, :, :, None
                    ].expand(-1, -1, -1, P),
                    "B": torch.randn(bsz, 1, G, N, dtype=BF16, device="npu"),
                    "C": torch.randn(bsz, 1, G, N, dtype=BF16, device="npu"),
                }
            # 1. verify pass with per-step snapshots.
            verify_kwargs = operator_kwargs(case, with_cache=True)
            selective_state_update(**verify_kwargs, impl=impl_name)
            # 2. commit through the shipped gather-scatter kernel: the pool
            #    rows are the source, persistent slots the destination.
            last_steps = torch.full((bsz,), last_step, dtype=torch.int32, device="npu")
            move_intermediate_cache(
                case["state"][None],
                verify_kwargs["intermediate_states_buffer"][None],
                case["state_batch_indices"].long()[None],
                torch.arange(bsz, dtype=torch.int64, device="npu")[None],
                last_steps[None],
            )
            # 3. next decode step from the committed state.
            next_case = dict(case)
            next_case.update(next_inputs)
            next_case["out"] = torch.empty(bsz, 1, H, P, dtype=BF16, device="npu")
            next_case["cache_rows"] = None
            selective_state_update(**operator_kwargs(next_case), impl=impl_name)
            if impl_name == impl_ref:
                reference = next_case
            else:
                actual = next_case
        assert_accuracy(actual["out"], reference["out"])
        assert_accuracy(
            actual["state"],
            reference["state"],
            standard=state_standard(FP32),
        )


@pytest.mark.parametrize("T", [pytest.param(2, marks=pytest.mark.extra_checks), 4])
@pytest.mark.parametrize(
    "dims_key", [pytest.param("nano_tp1", marks=pytest.mark.extra_checks), "super_tp2"]
)
@pytest.mark.parametrize(
    "state_dtype", [FP32, pytest.param(BF16, marks=pytest.mark.extra_checks)]
)
def test_verify_matches_sequential_single_steps(T, dims_key, state_dtype):
    """T-step verify equals T single-step decodes run back to back.

    FP32 state must agree tightly. BF16 state accumulates one extra rounding
    per step in the single-step path (the state round-trips through BF16
    between steps); the per-step gap is recorded and bounded instead."""
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    H, G, P, N = DIMS[dims_key]
    bsz = 2

    case = make_case(dims_key, bsz, T, state_dtype, seed=17)
    reference = clone_inputs(case)
    ref_kwargs = operator_kwargs(reference, with_cache=True)
    selective_state_update(**ref_kwargs, impl=impl_ref)
    kwargs = operator_kwargs(case, with_cache=True)
    executor = make_executor(
        selective_state_update,
        kwargs=kwargs,
        impl=impl,
    )
    executor()
    pools = (
        kwargs["intermediate_states_buffer"],
        ref_kwargs["intermediate_states_buffer"],
    )
    # Snapshot rows: decoupled cache rows when provided, else the slot map.
    gather_rows = (
        case["cache_rows"]
        if case["cache_rows"] is not None
        else case["state_batch_indices"].long()
    )

    for target, impl_name in ((case, impl), (reference, impl_ref)):
        seq_state = target["state"].clone()
        seq_out = torch.empty(bsz, T, H, P, dtype=BF16, device="npu")
        step_states = []
        for step in range(T):
            step_case = {
                "state": seq_state,
                "x": target["x"][:, step : step + 1].contiguous(),
                "dt": target["dt"][:, step : step + 1].contiguous(),
                "A": target["A"],
                "B": target["B"][:, step : step + 1].contiguous(),
                "C": target["C"][:, step : step + 1].contiguous(),
                "D": target["D"],
                "z": (
                    target["z"][:, step : step + 1].contiguous()
                    if target["z"] is not None
                    else None
                ),
                "dt_bias": target["dt_bias"],
                "dt_softplus": True,
                "state_batch_indices": target["state_batch_indices"],
                "out": torch.empty(bsz, 1, H, P, dtype=BF16, device="npu"),
            }
            selective_state_update(**step_case, impl=impl_name)
            seq_out[:, step] = step_case["out"][:, 0]
            step_states.append(seq_state.clone())
        target["seq_out"] = seq_out
        target["seq_state"] = seq_state
        target["step_states"] = step_states

    for target, target_pool in zip((case, reference), pools):
        if state_dtype == FP32:
            assert_accuracy(target["out"], target["seq_out"])
            # Every snapshot equals the sequential state of its slot after
            # that step; the final snapshot equals the persistent state.
            slots = target["state_batch_indices"].long()
            for step in range(T):
                assert_accuracy(
                    target_pool[gather_rows, step],
                    target["step_states"][step][slots],
                    standard=state_standard(FP32),
                )
        else:
            # BF16 state: the single-step path round-trips the state through
            # BF16 between steps, the verify path accumulates in FP32.
            # Record the rounding gap as an RMS ratio, robust to zero
            # crossings in the output.
            delta = target["out"].float() - target["seq_out"].float()
            ratio = (
                delta.square().mean().sqrt()
                / (target["seq_out"].float().square().mean().sqrt() + 1e-8)
            ).item()
            assert (
                ratio < 5e-2
            ), f"BF16 single vs multi-step rounding gap too large: {ratio}"


@pytest.mark.extra_checks
@pytest.mark.parametrize("dims_key", ["super_tp2"])
def test_rerun_with_different_slot_layout(dims_key):
    """Same inputs, different slot map: the updated physical slots must
    follow the indices."""
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    case_a = make_case(dims_key, 4, 1, FP32, seed=23)
    case_b = make_case(dims_key, 4, 1, FP32, seed=23)
    # Identical inputs; only the slot map is reversed.
    case_b["state"] = case_a["state"].clone()
    for key in ("x", "dt", "B", "C"):
        case_b[key] = case_a[key].clone()
    for key in ("A", "D", "dt_bias"):
        case_b[key] = case_a[key]
    case_b["state_batch_indices"] = case_a["state_batch_indices"].flip(0)

    for case in (case_a, case_b):
        reference = clone_inputs(case)
        selective_state_update(**operator_kwargs(reference), impl=impl_ref)
        executor = make_executor(
            selective_state_update, kwargs=operator_kwargs(case), impl=impl
        )
        executor()
        assert_accuracy(case["out"], reference["out"])
        assert_accuracy(
            case["state"], reference["state"], standard=state_standard(FP32)
        )
    # The same physical slot set is written with permuted row data, so the
    # two pools must differ: the accessed slots followed the indices.
    assert not torch.equal(
        case_a["state"], case_b["state"]
    ), "slot layout must steer which row lands in which physical slot"


@pytest.mark.parametrize("dims_key,bsz,T,state_dtype", PERF_CASES)
def test_performance(dims_key, bsz, T, state_dtype):
    """End-to-end measurement with state restoration per iteration."""
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    # The verify case mirrors the MTP path: decoupled pool rows.
    case = make_case(dims_key, bsz, T, state_dtype, separate_cache_rows=T > 1)
    kwargs = operator_kwargs(case, with_cache=T > 1)
    initial_state = case["state"].clone()
    initial_pool = kwargs["intermediate_states_buffer"].clone() if T > 1 else None
    executor = make_executor(selective_state_update, kwargs=kwargs, impl=impl)

    def run():
        case["state"].copy_(initial_state)
        if initial_pool is not None:
            kwargs["intermediate_states_buffer"].copy_(initial_pool)
        return executor()

    run.func = executor.func
    run.impl, run.impl_ref, run.accuracy_checked = (
        executor.impl,
        executor.impl_ref,
        False,
    )
    if not get_skip_acc_check():
        reference = clone_inputs(case)
        reference_kwargs = operator_kwargs(reference, with_cache=T > 1)
        selective_state_update(**reference_kwargs, impl=impl_ref)
        run()
        assert_accuracy(case["out"], reference["out"])
        assert_accuracy(
            case["state"], reference["state"], standard=state_standard(state_dtype)
        )
        if T > 1:
            assert_accuracy(
                kwargs["intermediate_states_buffer"],
                reference_kwargs["intermediate_states_buffer"],
                standard=state_standard(state_dtype),
            )
        run.accuracy_checked = True

    # The test profiler includes the restoration copies in run().
    check_performance(run, enable_perf=True)


@pytest.mark.parametrize("dims_key", ["super_tp2"])
@pytest.mark.parametrize("T", [1, 4])
def test_npu_graph(dims_key, T):
    """NPU Graph capture/replay: fixed shapes, fresh contents per replay.

    Captures a decode (T=1) or MTP-verify (T>1) invocation with
    torch_npu.npu.graph after warming the Triton compilation, then
    replays with changed slot maps (including graph padding rows) and
    fresh input contents. Replay must match eager on identical inputs,
    slots no row addresses stay bit-identical, and the verify path must
    leave the persistent state elementwise invariant.
    """
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    torch_npu = pytest.importorskip("torch_npu")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    require_test_impl(selective_state_update, "triton")
    bsz = 8
    case = make_case(dims_key, bsz, T, FP32)
    verify = T > 1
    pool = None
    cache_rows = None
    if verify:
        H, G, P, N = DIMS[dims_key]
        pool = torch.zeros(bsz, T, H, P, N, dtype=FP32, device="npu")
        cache_rows = torch.arange(bsz, dtype=torch.int32, device="npu")

    def call(target, out_pool):
        selective_state_update(
            state=target["state"],
            x=target["x"],
            dt=target["dt"],
            A=target["A"],
            B=target["B"],
            C=target["C"],
            D=target["D"],
            z=target["z"],
            dt_bias=target["dt_bias"],
            dt_softplus=True,
            state_batch_indices=target["state_batch_indices"],
            out=target["out"],
            disable_state_update=verify,
            intermediate_states_buffer=out_pool,
            cache_steps=T if verify else None,
            intermediate_state_indices=cache_rows,
            impl="triton",
        )

    # Warm the Triton compilation before capture.
    warm = clone_inputs(case)
    call(warm, pool)
    torch.npu.synchronize()

    initial_state = case["state"].clone()
    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        call(case, pool)
    torch.npu.synchronize()

    def replay_and_check(indices_value):
        # Restore the pool state and swap the slot map, then snapshot the
        # reference inputs BEFORE the replay consumes them.
        case["state"].copy_(initial_state)
        case["state_batch_indices"].copy_(indices_value)
        if pool is not None:
            pool.zero_()
        reference = clone_inputs(case)
        graph.replay()
        torch.npu.synchronize()
        replayed_out = case["out"].clone()
        replayed_state = case["state"].clone()
        replayed_pool = pool.clone() if pool is not None else None

        if pool is not None:
            pool.zero_()
        call(reference, pool)
        torch.npu.synchronize()
        assert_accuracy(replayed_out, reference["out"])
        assert_accuracy(
            replayed_state, reference["state"], standard=state_standard(FP32)
        )
        if pool is not None:
            assert_accuracy(replayed_pool, pool, standard=state_standard(FP32))
            assert torch.equal(reference["state"], initial_state)
            assert torch.equal(replayed_state, initial_state)
        touched = reference["state_batch_indices"]
        assert_pool_untouched(replayed_state, initial_state, touched[touched >= 0])

    # Replay 1: a reordered slot map.
    replay_and_check(case["state_batch_indices"].flip(0))
    # Replay 2: graph padding rows.
    padded = case["state_batch_indices"].clone()
    padded[0] = -1
    padded[bsz // 2] = -1
    # Ensure the final physical slot is unaddressed in the padded replay.
    padded.masked_fill_(padded == initial_state.shape[0] - 1, -1)
    replay_and_check(padded)


@pytest.mark.parametrize("slot_mode", ["strided", "implicit"])
def test_slot_addressing(slot_mode):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, impl_ref = get_test_impls()
    require_distinct_impls(selective_state_update, impl, impl_ref)
    device = "npu"
    x = torch.ones(2, 2, 16, device=device)
    A = torch.zeros(2, 16, 16, device=device)
    B = torch.ones(2, 1, 16, device=device)
    kwargs = {}
    expected_state = [2, 3, 3, 4]
    expected_cache = None
    if slot_mode == "strided":
        kwargs["state_batch_indices"] = torch.tensor([0, 2, 1, 3], device=device)[::2]
        kwargs["intermediate_state_indices"] = torch.tensor(
            [1, 3, 0, 2], device=device
        )[::2]
        expected_out = [32, 48]
        expected_cache = [3, 2, -99, -99]
    else:
        expected_out = [32, 48]

    for backend in (impl, impl_ref):
        state = (
            torch.arange(1, 5, device=device, dtype=torch.float32)[:, None, None, None]
            .expand(4, 2, 16, 16)
            .contiguous()
        )
        out = torch.empty_like(x)
        if expected_cache is not None:
            pool = torch.full((4, 1, 2, 16, 16), -99.0, device=device)
            kwargs.update(intermediate_states_buffer=pool, cache_steps=1)

        selective_state_update(state, x, x, A, B, B, out=out, impl=backend, **kwargs)

        assert out[:, 0, 0].tolist() == expected_out
        assert state[:, 0, 0, 0].tolist() == expected_state
        if expected_cache is not None:
            assert pool[:, 0, 0, 0, 0].tolist() == expected_cache


@pytest.mark.extra_checks
@pytest.mark.parametrize("batch,steps", [(0, 1), (2, 0)])
@pytest.mark.parametrize("impl", ["auto", "torch_native"])
def test_empty_batch_or_steps_leaves_state_unchanged(batch, steps, impl):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    state = torch.randn(3, 2, 4, 8, device="npu")
    before = state.clone()
    x = torch.empty(batch, steps, 2, 4, device="npu")
    dt = torch.empty_like(x)
    A = torch.zeros(2, 4, 8, device="npu")
    B = torch.empty(batch, steps, 1, 8, device="npu")
    C = torch.empty_like(B)
    out = torch.empty_like(x)
    assert selective_state_update(state, x, dt, A, B, C, out=out, impl=impl) is None
    torch.testing.assert_close(state, before)


def test_rejects_invalid_metadata_before_dispatch():
    from sgl_kernel_npu.operators.mamba import selective_state_update

    state = torch.zeros(2, 2, 4, 8)
    x = torch.zeros(2, 3, 2, 4)
    A = torch.zeros(2, 4, 8)
    B = torch.zeros(2, 3, 1, 8)
    out = torch.empty_like(x)
    slots = torch.arange(2)

    def call(**kwargs):
        args = dict(state=state, x=x, dt=x, A=A, B=B, C=B, out=out)
        args.update(kwargs)
        return selective_state_update(**args)

    for name, value in (
        ("out", None),
        ("D", x),
        ("dt_bias", x),
        ("z", x[:1]),
        ("state_batch_indices", slots[:1]),
        ("intermediate_state_indices", slots[:, None]),
    ):
        with pytest.raises(ValueError, match=name):
            call(**{name: value})
    for name in ("state_batch_indices", "intermediate_state_indices"):
        with pytest.raises(TypeError, match=name):
            call(**{name: slots.float()})
    for axis in (1, 2, 3):
        with pytest.raises(ValueError, match="positive"):
            call(state=state.narrow(axis, 0, 0))
    with pytest.raises(ValueError, match="dimensions"):
        call(state=state[:, :1])
    with pytest.raises(ValueError, match="pool"):
        call(state=state[:1])
    with pytest.raises(ValueError, match="B and C"):
        call(B=B[:, :, :, :-1], C=B[:, :, :, :-1])
    with pytest.raises(ValueError, match="state, x and A"):
        call(A=A[:, :, :-1])
    with pytest.raises(ValueError, match="cache_steps"):
        call(
            state_batch_indices=slots,
            intermediate_states_buffer=torch.zeros(2, 4, 2, 4, 8),
            cache_steps=3,
        )
    with pytest.raises(ValueError, match="cache_steps"):
        call(
            state_batch_indices=slots,
            intermediate_states_buffer=torch.zeros(2, 2, 2, 4, 8),
            cache_steps=2,
        )
    with pytest.raises(ValueError, match="cache_steps"):
        call(
            state_batch_indices=slots,
            intermediate_states_buffer=torch.zeros(2, 4, 2, 4, 8),
        )
    with pytest.raises(ValueError, match="snapshot pool"):
        call(
            state_batch_indices=slots,
            intermediate_states_buffer=torch.zeros(2, 4, 2, 4, 16)[..., ::2],
            cache_steps=4,
        )
    with pytest.raises(ValueError, match="dstate"):
        call(
            state=torch.zeros(2, 2, 4, 129),
            A=torch.zeros(2, 4, 129),
            B=torch.zeros(2, 3, 1, 129),
            C=torch.zeros(2, 3, 1, 129),
        )


def test_zero_steps_without_state_slots():
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    state = torch.empty(0, 2, 4, 8)
    x = torch.empty(2, 0, 2, 4)
    coeff = torch.empty(2, 0, 1, 8)
    assert (
        selective_state_update(
            state, x, x, torch.empty(2, 4, 8), coeff, coeff, out=torch.empty_like(x)
        )
        is None
    )


def test_snapshot_capacity_exceeds_steps():
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import selective_state_update

    case = make_case("super_tp8", 2, 2, FP32, separate_cache_rows=True)
    actual = operator_kwargs(case, with_cache=True)
    pool = actual["intermediate_states_buffer"]
    actual["intermediate_states_buffer"] = torch.full(
        (2, 4, *pool.shape[2:]), -7, device=pool.device
    )
    actual["cache_steps"] = 4
    expected = clone_inputs(actual)
    selective_state_update(**actual, impl="triton")
    selective_state_update(**expected, impl="torch_native")
    assert_accuracy(
        actual["intermediate_states_buffer"],
        expected["intermediate_states_buffer"],
        standard=state_standard(FP32),
    )


@pytest.mark.parametrize("slots", [0, 2])
def test_all_padding_starts_from_zero(slots):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    state = torch.ones(slots, 2, 4, 8, device="npu")
    x = torch.ones(2, 1, 2, 4, device="npu")
    A = torch.zeros(2, 4, 8, device="npu")
    B = torch.ones(2, 1, 1, 8, device="npu")
    indices = torch.full((2,), -1, dtype=torch.int32, device="npu")
    out = torch.empty_like(x)
    selective_state_update(
        state, x, x, A, B, B, state_batch_indices=indices, out=out, impl="torch_native"
    )
    torch.testing.assert_close(out, torch.full_like(out, 8))
    torch.testing.assert_close(state, torch.ones_like(state))
