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


@pytest.mark.parametrize("bsz", [1, 2, 3, 4, 8])
@pytest.mark.parametrize(
    "dims_key",
    ["nano_tp1", "nano_tp2", "super_tp1", "super_tp2", "super_tp8"],
)
@pytest.mark.parametrize("state_dtype", [FP32, BF16])
@pytest.mark.parametrize("with_z", [False, True])
def test_decode(bsz, dims_key, state_dtype, with_z):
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


@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp2"])
@pytest.mark.parametrize("state_dtype", [FP32, BF16])
def test_decode_dense_dt(dims_key, state_dtype):
    """Non-zero-stride dt/A takes the full (dim, dstate) dA path."""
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


@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp2"])
@pytest.mark.parametrize("state_dtype", [FP32, BF16])
def test_graph_padding(dims_key, state_dtype):
    """pad_slot_id rows never touch the pool; valid rows stay correct."""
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


@pytest.mark.parametrize("T", [2, 4])
@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp2"])
@pytest.mark.parametrize("state_dtype", [FP32, BF16])
def test_mtp_verify(T, dims_key, state_dtype):
    """disable_state_update keeps the pool intact; per-step snapshots land in
    the intermediate pool under decoupled rows."""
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


@pytest.mark.parametrize("T", [2, 4])
@pytest.mark.parametrize("dims_key", ["super_tp2"])
def test_mtp_commit_and_next_decode(T, dims_key):
    """verify -> move_intermediate_cache -> next decode, against the same
    implementation pair running the identical sequence. Covers no-valid-step
    (-1), partial and full commit."""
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


@pytest.mark.parametrize("T", [2, 4])
@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp2"])
@pytest.mark.parametrize("state_dtype", [FP32, BF16])
def test_verify_matches_sequential_single_steps(T, dims_key, state_dtype):
    """T-step verify equals T single-step decodes run back to back.

    FP32 state must agree tightly. BF16 state accumulates one extra rounding
    per step in the single-step path (the state round-trips through BF16
    between steps); the per-step gap is recorded and bounded instead."""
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
            print(f"BF16 single-vs-verify rounding RMS ratio: {ratio:.3e}")
            assert (
                ratio < 5e-2
            ), f"BF16 single vs multi-step rounding gap too large: {ratio}"


@pytest.mark.parametrize("dims_key", ["super_tp2"])
def test_rerun_with_different_slot_layout(dims_key):
    """Same inputs, different slot map: the updated physical slots must
    follow the indices."""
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


@pytest.fixture
def tree_case():
    from sgl_kernel_npu.operators.mamba import selective_state_update

    require_test_impl(selective_state_update, "torch_native")
    x = torch.tensor([1.0, 2.0, 4.0], device="npu").view(1, 3, 1, 1)
    state = torch.full((3, 1, 1, 1), 5.0, device="npu")
    return dict(
        state=state,
        x=x,
        dt=torch.ones_like(x),
        A=torch.zeros_like(state[0]),
        B=torch.ones_like(x),
        C=torch.ones_like(x),
        state_batch_indices=torch.tensor([2], device="npu", dtype=torch.int32),
        intermediate_states_buffer=torch.full((4, 3, 1, 1, 1), -99.0, device="npu"),
        cache_steps=3,
        retrieve_parent_token=torch.tensor(
            [[-1, 0, 0]], device="npu", dtype=torch.int32
        ),
        intermediate_state_indices=torch.tensor([1], device="npu", dtype=torch.int32),
        out=torch.empty_like(x),
        disable_state_update=True,
        impl="torch_native",
    )


def test_torch_native_tree_reloads_parent_snapshot(tree_case):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    initial_state = tree_case["state"].clone()
    selective_state_update(**tree_case)
    # Steps 1 and 2 are siblings. Both start from the snapshot of step 0.
    expected = torch.tensor([6.0, 8.0, 10.0], device="npu")
    pool = tree_case["intermediate_states_buffer"]
    assert torch.equal(tree_case["out"].flatten(), expected)
    assert torch.equal(pool[1].flatten(), expected)
    assert torch.equal(pool[::2], torch.full_like(pool[::2], -99.0))
    assert torch.equal(pool[3], torch.full_like(pool[3], -99.0))
    assert torch.equal(tree_case["state"], initial_state)


@pytest.mark.parametrize(
    "invalid,error",
    [
        ("missing_pool", "requires intermediate_states_buffer"),
        ("missing_slot_map", "requires intermediate_states_buffer"),
        ("parent_shape", "must have shape"),
        ("parent_dtype", "must have dtype int32 or int64"),
        ("future_parent", "must reference an earlier step"),
    ],
)
def test_torch_native_tree_validates_metadata(tree_case, invalid, error):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    parent = tree_case["retrieve_parent_token"]
    if invalid == "missing_pool":
        tree_case["intermediate_states_buffer"] = None
    elif invalid == "missing_slot_map":
        tree_case["state_batch_indices"] = None
    elif invalid == "parent_shape":
        tree_case["retrieve_parent_token"] = parent.flatten()
    elif invalid == "parent_dtype":
        tree_case["retrieve_parent_token"] = parent.float()
    else:
        parent[0, 1] = 2

    with pytest.raises(ValueError, match=error):
        selective_state_update(**tree_case)


@pytest.mark.parametrize("slot_mode", ["strided", "invalid", "implicit"])
def test_slot_addressing(slot_mode):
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
    elif slot_mode == "invalid":
        kwargs["state_batch_indices"] = torch.tensor([0, 7], device=device)
        kwargs["intermediate_state_indices"] = torch.tensor([-1, 0], device=device)
        expected_out = [32, 16]
        expected_state = [2, 2, 3, 4]
        expected_cache = [-99, -99, -99, -99]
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


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize(
    "name,invalid,error",
    [
        ("out", lambda t: t[..., :0], "out must be preallocated"),
        ("cache_steps", float, "cache_steps must be an integer"),
        ("state_batch_indices", lambda t: t.float(), "dtype int32 or int64"),
        ("state_batch_indices", lambda t: t.cpu(), "same device"),
        ("intermediate_state_indices", lambda t: t.float(), "dtype int32 or int64"),
        ("intermediate_state_indices", lambda t: t.cpu(), "same device"),
        ("intermediate_states_buffer", lambda t: t.int(), "floating-point dtype"),
        ("intermediate_states_buffer", lambda t: t.cpu(), "same device"),
        ("intermediate_states_buffer", lambda t: t.transpose(0, 1), "contiguous"),
    ],
)
def test_decode_and_linear_verify_validate_arguments(
    tree_case, name, invalid, error, impl
):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    require_test_impl(selective_state_update, impl)
    case = tree_case
    case["impl"] = impl
    case.pop("retrieve_parent_token")
    case["intermediate_states_buffer"] = case["intermediate_states_buffer"][:3]
    if name in ("state_batch_indices", "out"):
        # Decode does not use a snapshot pool.
        case.update(
            disable_state_update=False,
            intermediate_states_buffer=None,
            intermediate_state_indices=None,
            cache_steps=None,
        )
        for key in ("x", "dt", "B", "C", "out"):
            case[key] = case[key][:, :1]
    case[name] = invalid(case[name])
    with pytest.raises(ValueError, match=error):
        selective_state_update(**case)


def test_selective_state_update_snapshot_requires_slot_map():
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, _ = get_test_impls()
    require_test_impl(selective_state_update, impl)
    case = make_case("nano_tp1", 1, 2, FP32)
    kwargs = operator_kwargs(case, with_cache=True)
    kwargs["state_batch_indices"] = None
    with pytest.raises(
        ValueError, match="intermediate_states_buffer requires state_batch_indices"
    ):
        selective_state_update(**kwargs, impl=impl)


@pytest.mark.parametrize("dt_value", [-30.0, -20.0, -18.0, -10.0, 20.0, 21.0])
def test_selective_state_update_stable_softplus(dt_value):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, _ = get_test_impls()
    require_test_impl(selective_state_update, impl)
    dev = "npu"
    state = torch.zeros((1, 1, 16, 16), device=dev, dtype=FP32)
    x = torch.ones((1, 1, 16), device=dev, dtype=FP32)
    dt = torch.full_like(x, dt_value)
    A = -torch.ones((1, 16, 16), device=dev, dtype=FP32)
    B = C = torch.ones((1, 1, 16), device=dev, dtype=FP32)
    out = torch.empty_like(x)
    selective_state_update(state, x, dt, A, B, C, dt_softplus=True, out=out, impl=impl)
    expected = torch.nn.functional.softplus(torch.tensor(dt_value, device="cpu")).item()
    torch.testing.assert_close(
        state, torch.full_like(state, expected), atol=0, rtol=1e-3
    )
    torch.testing.assert_close(
        out, torch.full_like(out, 16 * expected), atol=0, rtol=1e-3
    )


def test_selective_state_update_device_and_empty_batch():
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, _ = get_test_impls()
    require_test_impl(selective_state_update, impl)
    case = make_case("nano_tp1", 1, 1, FP32)
    kwargs = operator_kwargs(case)
    with pytest.raises(ValueError, match="out must be on the same device as state"):
        selective_state_update(**dict(kwargs, out=kwargs["out"].cpu()), impl=impl)

    for name in ("x", "dt", "B", "C", "out", "state_batch_indices"):
        kwargs[name] = kwargs[name][:0]
    before = kwargs["state"].clone()
    assert selective_state_update(**kwargs, impl=impl) is None
    torch.testing.assert_close(kwargs["state"], before, atol=0, rtol=0)


@pytest.mark.parametrize("nheads,dim,dstate", [(0, 4, 8), (1, 0, 8), (1, 4, 0)])
def test_selective_state_update_rejects_empty_state_axes(nheads, dim, dstate):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, _ = get_test_impls()
    require_test_impl(selective_state_update, impl)
    device = "npu"
    state = torch.empty((1, nheads, dim, dstate), device=device)
    x = torch.empty((1, nheads, dim), device=device)
    A = torch.empty((nheads, dim, dstate), device=device)
    B = torch.empty((1, 1, dstate), device=device)
    with pytest.raises(ValueError, match="nheads, dim and dstate must be positive"):
        selective_state_update(state, x, x, A, B, B, out=torch.empty_like(x), impl=impl)


@pytest.mark.parametrize("dstate", [37, 512, 1024])
def test_selective_state_update_low_dimensional_tails_and_custom_pad(dstate):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    impl, _ = get_test_impls()
    require_test_impl(selective_state_update, impl)
    device = "npu"
    dim = 19
    x = torch.ones((2, dim), device=device)
    state = torch.ones((2, dim, dstate), device=device)
    A = torch.zeros((dim, dstate), device=device)
    B = torch.ones((2, dstate), device=device)
    D = torch.ones(dim, device=device)
    out = torch.empty_like(x)
    selective_state_update(
        state,
        x,
        x,
        A,
        B,
        B,
        D=D,
        dt_bias=D,
        state_batch_indices=torch.tensor([0, 1], device=device),
        pad_slot_id=1,
        out=out,
        impl=impl,
    )
    torch.testing.assert_close(out[0], torch.full_like(out[0], 3 * dstate + 1))
    torch.testing.assert_close(out[1], torch.full_like(out[1], 2 * dstate + 1))
    torch.testing.assert_close(state[0], torch.full_like(state[0], 3))
    torch.testing.assert_close(state[1], torch.ones_like(state[1]))


def test_selective_state_update_triton_rejects_tree_draft(tree_case):
    from sgl_kernel_npu.operators.mamba import selective_state_update

    require_test_impl(selective_state_update, "triton")
    with pytest.raises(NotImplementedError, match="retrieve_parent_token"):
        selective_state_update(**dict(tree_case, impl="triton"))
