"""Tests for attention.gdn.fused_gdn_commit public API."""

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

# Production Qwen3.8-27B (48 GDN layers, GQA=3) and Qwen3.5-9B (24 GDN layers, GQA=2)
perf_shape = [
    (48, 1, 4, 16, 48),
    (48, 32, 4, 16, 48),
    (48, 32, 8, 16, 48),
    (24, 32, 4, 16, 32),
]


def generate_data(num_layers, bs, k_ver, nk, nv, with_track):
    torch.npu.manual_seed(99)
    d = 128
    num_slots = max(16, 2 * bs + 6)
    ssm_states_all = (
        torch.randn((num_layers, num_slots, nv, d, d), dtype=torch.bfloat16) * 0.1
    )
    rec_k = torch.randn((num_layers, bs, k_ver, nk, d), dtype=torch.bfloat16) * 0.15
    rec_v = torch.randn((num_layers, bs, k_ver, nv, d), dtype=torch.bfloat16) * 0.15
    # Negative cumulative decay log-probs (monotonically decreasing along K)
    g_steps = -torch.rand((num_layers, bs, k_ver, nv), dtype=torch.float32) * 0.25
    rec_g = torch.cumsum(g_steps, dim=2)

    dst_slots = torch.arange(1, bs + 1, dtype=torch.int64)
    last_steps = torch.arange(bs, dtype=torch.int64) % k_ver
    if bs >= 4:
        # Exercise negative skip slot on last row
        dst_slots[-1] = -1

    if with_track:
        track_slots = torch.arange(bs + 2, 2 * bs + 2, dtype=torch.int64)
        track_steps = torch.clamp(last_steps - 1, min=0)
        track_steps[1::2] = -1
        if bs >= 4:
            track_slots[-1] = -1
    else:
        track_slots = None
        track_steps = None

    return (
        ssm_states_all,
        rec_k,
        rec_v,
        rec_g,
        dst_slots,
        last_steps,
        track_slots,
        track_steps,
    )


@pytest.mark.parametrize(
    "num_layers,bs,k_ver,nk,nv",
    [
        pytest.param(48, 1, 4, 16, 48, id="qwen38-27b-48L-mtp-bs1"),
        pytest.param(48, 32, 4, 16, 48, id="qwen38-27b-48L-mtp-bs32"),
        pytest.param(48, 32, 8, 16, 48, id="qwen38-27b-48L-dspark-bs32"),
        pytest.param(24, 32, 4, 16, 32, id="qwen35-9b-24L-gqa2-bs32"),
        pytest.param(4, 6, 12, 8, 32, id="edge-gqa4-k12"),
        pytest.param(4, 5, 3, 16, 16, id="edge-gqa1-k3"),
    ],
)
@pytest.mark.parametrize("with_track", [False, True])
def test_fused_gdn_commit(num_layers, bs, k_ver, nk, nv, with_track):
    from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit

    (
        ssm_states_all,
        rec_k,
        rec_v,
        rec_g,
        dst_slots,
        last_steps,
        track_slots,
        track_steps,
    ) = generate_data(num_layers, bs, k_ver, nk, nv, with_track)
    impl, impl_ref = get_test_impls()
    kw = {"track_slots": track_slots, "track_steps": track_steps}
    args = (ssm_states_all, rec_k, rec_v, rec_g, dst_slots, last_steps)

    accuracy_checked = False
    if not get_skip_acc_check():
        require_distinct_impls(fused_gdn_commit, impl, impl_ref)
        ssm_ref = ssm_states_all.clone()
        ssm_act = ssm_states_all.clone()
        ret_ref = fused_gdn_commit(
            ssm_ref, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl_ref
        )
        ret_act = fused_gdn_commit(
            ssm_act, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl
        )
        assert ret_act.data_ptr() == ssm_act.data_ptr()
        assert ret_ref.data_ptr() == ssm_ref.data_ptr()
        assert_accuracy(
            ssm_act,
            ssm_ref,
            standard={"torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2)},
        )
        accuracy_checked = True

    executor = make_executor(
        fused_gdn_commit,
        args=args,
        kwargs=kw,
        impl=impl,
        impl_ref=impl_ref,
        accuracy_checked=accuracy_checked,
    )
    check_performance(
        executor,
        enable_perf=((num_layers, bs, k_ver, nk, nv) in perf_shape and not with_track),
    )


@pytest.mark.parametrize("k_ver", [4, 12])
def test_fused_gdn_commit_out_of_range_slots(k_ver):
    """Out-of-range dst_slots or track_slots (>= num_slots or < 0) must be skipped safely
    without corrupting the state pool or affecting other valid requests."""
    from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit

    torch.npu.manual_seed(123 + k_ver)
    num_layers, num_slots, nk, nv, d = 2, 8, 4, 8, 128
    bs = 7
    ssm0 = torch.randn((num_layers, num_slots, nv, d, d), dtype=torch.bfloat16) * 0.1
    rec_k = torch.randn((num_layers, bs, k_ver, nk, d), dtype=torch.bfloat16) * 0.15
    rec_v = torch.randn((num_layers, bs, k_ver, nv, d), dtype=torch.bfloat16) * 0.15
    rec_g = -torch.cumsum(
        torch.rand((num_layers, bs, k_ver, nv), dtype=torch.float32) * 0.2, dim=2
    )

    # Request breakdown:
    #   b=0: valid dst=0, valid track=5            -> both dst=0 and track=5 updated
    #   b=1: valid dst=1, track=num_slots (OOB)    -> dst=1 updated, track skipped
    #   b=2: valid dst=2, track=num_slots+3 (OOB)  -> dst=2 updated, track skipped
    #   b=3: dst=num_slots (OOB), valid track=4    -> request skipped (slot 4 untouched!)
    #   b=4: dst=num_slots+7 (OOB), valid track=6  -> request skipped (slot 6 untouched!)
    #   b=5: dst=-1 (negative), valid track=7      -> request skipped (slot 7 untouched!)
    #   b=6: valid dst=3, track=-1 (negative)      -> dst=3 updated, track skipped
    dst_slots = torch.tensor(
        [0, 1, 2, num_slots, num_slots + 7, -1, 3], dtype=torch.int32
    )
    last_steps = torch.tensor([k_ver - 1, 2, 1, 1, 0, 2, 0], dtype=torch.int32)
    track_slots = torch.tensor(
        [5, num_slots, num_slots + 3, 4, 6, 7, -1], dtype=torch.int32
    )
    track_steps = torch.tensor([1, 0, 0, 0, 0, 0, 0], dtype=torch.int32)

    impl, impl_ref = get_test_impls()
    kw = {"track_slots": track_slots, "track_steps": track_steps}

    ssm_act = ssm0.clone()
    if not get_skip_acc_check():
        require_distinct_impls(fused_gdn_commit, impl, impl_ref)
        ssm_ref = ssm0.clone()
        fused_gdn_commit(
            ssm_ref, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl_ref
        )
        fused_gdn_commit(
            ssm_act, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl
        )
        assert_accuracy(
            ssm_act,
            ssm_ref,
            standard={"torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2)},
        )
    else:
        require_test_impl(fused_gdn_commit, impl)
        fused_gdn_commit(
            ssm_act, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl
        )

    assert torch.isfinite(ssm_act).all()
    # Valid destination slots (0, 1, 2, 3) and valid tracking slot (5) must be updated.
    for slot in (0, 1, 2, 3, 5):
        assert not torch.equal(
            ssm_act[:, slot], ssm0[:, slot]
        ), f"Valid slot {slot} was unexpectedly unchanged"
    # Slots 4, 6, 7 were only paired with invalid dst_slots and must be bitwise untouched.
    for slot in (4, 6, 7):
        assert torch.equal(
            ssm_act[:, slot], ssm0[:, slot]
        ), f"Untouched slot {slot} was unexpectedly modified"


@pytest.mark.parametrize("k_ver", [4, 12])
def test_fused_gdn_commit_int64_overflow_slots(k_ver):
    """Out-of-range int64 slots and steps that wrap modulo 2**32 into valid int32
    indices must be skipped without overwriting aliased slots."""
    from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit

    torch.npu.manual_seed(456 + k_ver)
    num_layers, num_slots, nk, nv, d = 2, 10, 4, 8, 128
    bs = 7
    ssm0 = torch.randn((num_layers, num_slots, nv, d, d), dtype=torch.bfloat16) * 0.1
    rec_k = torch.randn((num_layers, bs, k_ver, nk, d), dtype=torch.bfloat16) * 0.15
    rec_v = torch.randn((num_layers, bs, k_ver, nv, d), dtype=torch.bfloat16) * 0.15
    rec_g = -torch.cumsum(
        torch.rand((num_layers, bs, k_ver, nv), dtype=torch.float32) * 0.2, dim=2
    )

    # Request breakdown (all int64):
    #   b=0: valid dst=3, valid track=5                        -> slots 3 and 5 updated
    #   b=1: dst=2**32+1 (wraps to 1), valid track=4           -> skipped (slots 1, 4 untouched)
    #   b=2: dst=-2**32 (wraps to 0), valid track=6            -> skipped (slots 0, 6 untouched)
    #   b=3: dst=7, last=2**32 (wraps to 0), valid track=4     -> skipped (slots 7, 4 untouched)
    #   b=4: dst=7, last=-2**32+1 (wraps to 1), valid track=6  -> skipped (slots 7, 6 untouched)
    #   b=5: valid dst=8, track=2**32+2 (wraps to 2)           -> slot 8 updated, slot 2 untouched
    #   b=6: valid dst=9, track=6, track_step=2**32 (wraps 0)  -> slot 9 updated, slot 6 untouched
    dst_slots = torch.tensor(
        [3, (1 << 32) + 1, -(1 << 32), 7, 7, 8, 9], dtype=torch.int64
    )
    last_steps = torch.tensor(
        [k_ver - 1, 1, 1, 1 << 32, -(1 << 32) + 1, 2, 1], dtype=torch.int64
    )
    track_slots = torch.tensor([5, 4, 6, 4, 6, (1 << 32) + 2, 6], dtype=torch.int64)
    track_steps = torch.tensor([1, 0, 0, 0, 0, 0, 1 << 32], dtype=torch.int64)

    impl, impl_ref = get_test_impls()
    kw = {"track_slots": track_slots, "track_steps": track_steps}

    ssm_act = ssm0.clone()
    if not get_skip_acc_check():
        require_distinct_impls(fused_gdn_commit, impl, impl_ref)
        ssm_ref = ssm0.clone()
        fused_gdn_commit(
            ssm_ref, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl_ref
        )
        fused_gdn_commit(
            ssm_act, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl
        )
        assert_accuracy(
            ssm_act,
            ssm_ref,
            standard={"torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2)},
        )
    else:
        require_test_impl(fused_gdn_commit, impl)
        fused_gdn_commit(
            ssm_act, rec_k, rec_v, rec_g, dst_slots, last_steps, **kw, impl=impl
        )

    assert torch.isfinite(ssm_act).all()
    for slot in (3, 5, 8, 9):
        assert not torch.equal(
            ssm_act[:, slot], ssm0[:, slot]
        ), f"Valid slot {slot} was unexpectedly unchanged"
    for slot in (0, 1, 2, 4, 6, 7):
        assert torch.equal(
            ssm_act[:, slot], ssm0[:, slot]
        ), f"Aliased/untouched slot {slot} was unexpectedly modified"
