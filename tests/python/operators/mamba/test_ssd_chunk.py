import math

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# (nheads, ngroups, headdim, dstate) per model / TP degree.
DIMS = {
    "nano_tp1": (96, 8, 80, 128),
    "super_tp1": (128, 8, 64, 128),
    "super_tp2": (64, 4, 64, 128),
}

BF16 = torch.bfloat16
FP32 = torch.float32

# The torch-native oracles mirror the baseline's operand casts (BF16 dots
# with FP32 accumulation), so the pair comparison is tight; the end-to-end
# chain against the token-recurrence oracle carries one extra BF16 rounding
# per dot and is compared more loosely.
IMPL_STANDARD = {"torch.float32": AccuracyStandard(1e-4, 1e-4)}
SCAN_STANDARD = {**IMPL_STANDARD, "torch.bfloat16": AccuracyStandard(1e-2, 1e-2)}

PERF_STATE_CASES = {("super_tp1", 128)}
PERF_SCAN_CASES = {("super_tp2", 128, "packed_init")}
PERF_VARLEN_CASES = {("super_tp2", 128, True)}


def _chunk_cumsum(
    dt,
    A,
    chunk_size,
    dt_bias=None,
    dt_softplus=True,
    dt_limit=(0.0, float("inf")),
):
    """dt preprocessing and dA cumsum per chunk (FP32), baseline convention.

    dt [batch, seqlen, nheads] -> dt_out/dA_cumsum
    [batch, nheads, nchunks, chunk_size]. Applies the baseline's
    softplus branch and the [dt_min, dt_max] clamp before the cumsum;
    positions past seqlen stay zero.
    """
    batch, seqlen, nheads = dt.shape
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    dtf = dt.float()
    if dt_bias is not None:
        dtf = dtf + dt_bias.float()
    if dt_softplus:
        dtf = torch.nn.functional.softplus(dtf)
    dtf = torch.clamp(dtf, min=dt_limit[0], max=dt_limit[1])
    dt_pad = torch.zeros(
        batch, nchunks * chunk_size, nheads, dtype=torch.float32, device=dt.device
    )
    dt_pad[:, :seqlen] = dtf
    dt_out = dt_pad.view(batch, nchunks, chunk_size, nheads).permute(0, 3, 1, 2)
    dA = dt_out * A.float().view(1, nheads, 1, 1)
    dA_cumsum = dA.cumsum(dim=-1)
    return dA_cumsum.contiguous(), dt_out.contiguous()


def make_case(dims_key, lens, K, *, seed=0, with_init=False, dt_bias=True):
    """Packed batch: cu_seqlens lens laid out contiguously in one row."""
    H, G, P, N = DIMS[dims_key]
    total = sum(lens)
    torch.manual_seed(seed)
    x = torch.randn(1, total, H, P, dtype=BF16, device="npu")
    B = torch.randn(1, total, G, N, dtype=BF16, device="npu")
    C = torch.randn(1, total, G, N, dtype=BF16, device="npu")
    dt_tok = torch.randn(1, total, H, dtype=FP32, device="npu")
    A = -torch.rand(H, dtype=FP32, device="npu")
    dt_bias = torch.randn(H, dtype=FP32, device="npu") if dt_bias else None
    dA_cumsum, dt_out = _chunk_cumsum(dt_tok, A, K, dt_bias=dt_bias)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device="npu")
    seq_idx = torch.zeros(1, total, dtype=torch.int32, device="npu")
    for r, (start, end) in enumerate(zip(cu[:-1], cu[1:])):
        seq_idx[0, int(start) : int(end)] = r
    init = None
    if with_init:
        init = torch.randn(len(lens), H, P, N, dtype=FP32, device="npu")
    chunk_indices, chunk_offsets = pseudo_chunks(cu, K, total)
    return dict(
        x=x,
        B=B,
        C=C,
        dt=dt_out,
        dA_cumsum=dA_cumsum,
        A=A,
        dt_tok=dt_tok,
        dt_bias=dt_bias,
        cu=cu,
        seq_idx=seq_idx,
        init=init,
        K=K,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        dims_key=dims_key,
        lens=lens,
    )


def pseudo_chunks(cu, K, total):
    """SGLang's logical-chunk split at request and physical chunk bounds."""
    n = math.ceil(total / K) + int((cu[:-1] % K > 0).sum())
    chunk_indices = torch.arange(int(n), dtype=torch.int, device=cu.device)
    chunk_offsets = torch.zeros(int(n), dtype=torch.int, device=cu.device)
    p = 0
    for start, end in zip(cu[:-1], cu[1:]):
        p += int(start) % K > 0
        lo = int(start) // K + p
        hi = int(end) // K + p + (int(end) % K > 0)
        chunk_indices[lo:hi] -= p
        chunk_offsets[lo] = int(start) % K
    return chunk_indices, chunk_offsets


def chunk_bmm(C, B, chunk_size, seq_idx=None):
    """Build the FP32 C @ B.T blocks for direct scan tests."""
    batch, seqlen, groups, dstate = B.shape
    nchunks = math.ceil(seqlen / chunk_size)
    padding = nchunks * chunk_size - seqlen

    def blocks(tensor):
        padded = torch.nn.functional.pad(tensor, (0, 0, 0, 0, 0, padding))
        return padded.reshape(batch, nchunks, chunk_size, groups, dstate).transpose(
            2, 3
        )

    cb = blocks(C).float() @ blocks(B).float().transpose(-2, -1)
    if seq_idx is not None:
        ids = torch.nn.functional.pad(seq_idx, (0, padding), value=-1).reshape(
            batch, nchunks, chunk_size
        )
        cb.masked_fill_((ids[..., :, None] != ids[..., None, :]).unsqueeze(2), 0)
    return cb


def clone_case(case, keys):
    return {
        key: (case[key].clone() if isinstance(case[key], torch.Tensor) else case[key])
        for key in keys
    }


def token_recurrence(case):
    """Requirement's oracle: per-request FP32 token recurrence.

    Applies the same dt bias/softplus/clamp as the chain, records the
    output of every token, the final state per request and the state after
    every consumed position.
    """
    H, G, P, N = DIMS[case["dims_key"]]
    x, B, C = case["x"], case["B"], case["C"]
    dt_tok, A, cu = case["dt_tok"], case["A"], case["cu"]
    dt_bias = case["dt_bias"]
    dtf = dt_tok.float()
    if dt_bias is not None:
        dtf = dtf + dt_bias.float()
    dtf = torch.nn.functional.softplus(dtf).clamp_min(0.0)
    A_f = A.float()
    out = torch.empty_like(x)
    final = torch.zeros(len(cu) - 1, H, P, N, dtype=FP32, device="npu")
    states_at = {}
    for r, (start, end) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        s = (
            case["init"][r].float().clone()
            if case["init"] is not None
            else torch.zeros(H, P, N, dtype=FP32, device="npu")
        )
        for pos in range(start, end):
            dt_p = dtf[0, pos]
            dA = torch.exp(A_f * dt_p)
            B_h = B[0, pos].float().repeat_interleave(H // G, dim=0)
            C_h = C[0, pos].float().repeat_interleave(H // G, dim=0)
            s = (
                s * dA[:, None, None]
                + x[0, pos].float()[:, :, None] * dt_p[:, None, None] * B_h[:, None, :]
            )
            out[0, pos] = ((s * C_h[:, None, :]).sum(-1)).to(out.dtype)
            states_at[pos] = s.clone()
        final[r] = s
    return out, final, states_at


def chain(case, impl):
    """Full prefill chain with the three replaced kernels from this repo.

    The retained SGLang stages (state passing, bmm) come from the editable
    sglang install; skip when it is unavailable.
    """
    pytest.importorskip("einops")
    sglang_state_passing = pytest.importorskip(
        "sglang.kernels.ops.mamba.triton_ops.ssd_state_passing",
    )._state_passing_fwd
    sglang_bmm = pytest.importorskip(
        "sglang.kernels.ops.mamba.triton_ops.ssd_bmm",
    )._bmm_chunk_fwd
    from einops import rearrange
    from sgl_kernel_npu.operators.mamba import (
        ssd_chunk_scan_fwd,
        ssd_chunk_state_fwd,
        ssd_chunk_state_varlen,
    )

    N = DIMS[case["dims_key"]][-1]
    K = case["K"]
    states = ssd_chunk_state_fwd(
        B=case["B"],
        x=case["x"],
        dt=case["dt"],
        dA_cumsum=case["dA_cumsum"],
        seq_idx=case["seq_idx"],
        impl=impl,
    )
    init = case["init"]
    states, _ = sglang_state_passing(
        rearrange(states, "... p n -> ... (p n)"),
        case["dA_cumsum"],
        initial_states=(
            rearrange(init, "... p n -> ... (p n)") if init is not None else None
        ),
        seq_idx=case["seq_idx"],
        chunk_size=K,
        out_dtype=FP32,
        # Packed rows: cont-batched regardless of initial states, matching
        # the SGLang wrapper's is_cont_batched=cu_seqlens is not None.
        is_cont_batched=True,
        chunk_offsets=case["chunk_offsets"],
    )
    states = rearrange(states, "... (p n) -> ... p n", n=N)
    cb = sglang_bmm(
        case["C"], case["B"], K, seq_idx=case["seq_idx"], output_dtype=torch.float32
    )
    out = torch.empty_like(case["x"])
    ssd_chunk_scan_fwd(
        cb=cb,
        x=case["x"],
        dt=case["dt"],
        dA_cumsum=case["dA_cumsum"],
        C=case["C"],
        states=states,
        D=None,
        z=None,
        seq_idx=case["seq_idx"],
        chunk_indices=case["chunk_indices"],
        chunk_offsets=case["chunk_offsets"],
        initial_states=init,
        out=out,
        impl=impl,
    )
    varlen_states = ssd_chunk_state_varlen(
        case["B"].squeeze(0),
        case["x"].squeeze(0),
        case["dt"].squeeze(0),
        case["dA_cumsum"].squeeze(0),
        case["cu"],
        states.squeeze(0),
        initial_states=init,
        impl=impl,
    )
    return out, varlen_states, states


@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp1"])
@pytest.mark.parametrize("K", [128, 256])
def test_chunk_state_fwd(dims_key, K):
    """Lengths K-1 / K / K+1 packed in one row, plus a long request."""
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_state_fwd, impl)
    case = make_case(dims_key, [K - 1, K, K + 1], K, seed=1)
    kwargs = clone_case(case, ("B", "x", "dt", "dA_cumsum", "seq_idx"))
    executor = check_accuracy(
        ssd_chunk_state_fwd, kwargs=kwargs, standard=IMPL_STANDARD
    )
    check_performance(executor, enable_perf=(dims_key, K) in PERF_STATE_CASES)


@pytest.mark.parametrize("dims_key", ["super_tp2"])
@pytest.mark.parametrize("K", [128, 256])
def test_chunk_state_fwd_multichunk(dims_key, K):
    """A request spanning multiple chunks."""
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_state_fwd, impl, impl_ref)
    case = make_case(dims_key, [K - 1, 3 * K + 5], K, seed=2)
    keys = ("B", "x", "dt", "dA_cumsum", "seq_idx")
    expected = ssd_chunk_state_fwd(**clone_case(case, keys), impl=impl_ref)
    executor = make_executor(
        ssd_chunk_state_fwd, kwargs=clone_case(case, keys), impl=impl
    )
    actual = executor()
    assert_accuracy(actual, expected, standard=IMPL_STANDARD)


def test_chunk_state_fwd_interleaved_projection():
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_state_fwd, impl, impl_ref)
    case = make_case("super_tp2", [127, 2, 130], 128, seed=3)
    x, B = case["x"], case["B"]
    projection = torch.cat((x.flatten(2), B.flatten(2), case["C"].flatten(2)), dim=-1)
    x_view, B_view, _ = projection.split(
        (x.shape[2] * x.shape[3], B.shape[2] * B.shape[3], B.shape[2] * B.shape[3]),
        dim=-1,
    )
    kwargs = clone_case(case, ("dt", "dA_cumsum", "seq_idx"))
    expected = ssd_chunk_state_fwd(B, x, **kwargs, impl=impl_ref)
    states = torch.empty_like(expected)
    actual = ssd_chunk_state_fwd(
        B_view.view_as(B), x_view.view_as(x), **kwargs, states=states, impl=impl
    )
    assert actual is states
    assert_accuracy(actual, expected, standard=IMPL_STANDARD)


@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp2"])
@pytest.mark.parametrize("K", [128, 256])
@pytest.mark.parametrize("with_init", [False, True])
def test_chunk_state_varlen(dims_key, K, with_init):
    """K-1/K/K+1 requests; warm prefixes take per-request initial states."""
    from sgl_kernel_npu.operators.mamba import (
        ssd_chunk_state_fwd,
        ssd_chunk_state_varlen,
    )

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_state_varlen, impl)
    case = make_case(dims_key, [K - 1, K, K + 1], K, seed=3, with_init=with_init)
    chunk_states = ssd_chunk_state_fwd(
        **clone_case(case, ("B", "x", "dt", "dA_cumsum", "seq_idx")),
        impl=impl,
    ).squeeze(0)

    kwargs = dict(
        B=case["B"].squeeze(0),
        x=case["x"].squeeze(0),
        dt=case["dt"].squeeze(0),
        dA_cumsum=case["dA_cumsum"].squeeze(0),
        cu_seqlens=case["cu"],
        chunk_states=chunk_states,
        initial_states=case["init"],
    )
    executor = check_accuracy(
        ssd_chunk_state_varlen, kwargs=kwargs, standard=IMPL_STANDARD
    )
    check_performance(
        executor, enable_perf=(dims_key, K, with_init) in PERF_VARLEN_CASES
    )
    # Cold requests that begin inside the tail chunk must use zero initial state.
    # The chain test also checks this behavior against the token oracle.


@pytest.mark.parametrize("dims_key", ["nano_tp1", "super_tp2"])
@pytest.mark.parametrize("K", [128, 256])
@pytest.mark.parametrize("flags", ["plain", "dz", "packed_init"])
def test_chunk_scan_fwd(dims_key, K, flags):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd, ssd_chunk_state_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_scan_fwd, impl)
    H, _, P, _ = DIMS[dims_key]
    with_init = flags == "packed_init"
    case = make_case(
        dims_key,
        [K - 1, K, K + 1],
        K,
        seed=4,
        with_init=with_init,
    )
    seq_idx = case["seq_idx"] if with_init else None
    states = ssd_chunk_state_fwd(
        **clone_case(case, ("B", "x", "dt", "dA_cumsum")),
        seq_idx=seq_idx,
        impl=impl,
    )
    cb = chunk_bmm(case["C"], case["B"], K, seq_idx)
    D = torch.randn(H, dtype=FP32, device="npu")[:, None].expand(H, P)
    z = torch.randn_like(case["x"]) if flags == "dz" else None
    kwargs = dict(
        cb=cb,
        x=case["x"],
        dt=case["dt"],
        dA_cumsum=case["dA_cumsum"],
        C=case["C"],
        states=states,
        D=D if flags != "plain" else None,
        z=z,
        seq_idx=seq_idx,
        chunk_indices=case["chunk_indices"] if with_init else None,
        chunk_offsets=case["chunk_offsets"] if with_init else None,
        initial_states=case["init"],
        out=torch.empty_like(case["x"]),
    )
    executor = check_accuracy(
        ssd_chunk_scan_fwd,
        kwargs=kwargs,
        standard=SCAN_STANDARD,
        mutable_kwargs=("out",),
    )
    check_accuracy(
        ssd_chunk_scan_fwd,
        kwargs=dict(kwargs, out=torch.empty_like(case["x"], dtype=FP32)),
        standard=SCAN_STANDARD,
        mutable_kwargs=("out",),
    )
    check_performance(executor, enable_perf=(dims_key, K, flags) in PERF_SCAN_CASES)


def _rms_ratio(actual, expected):
    delta = actual.float() - expected.float()
    return (
        delta.square().mean().sqrt() / (expected.float().square().mean().sqrt() + 1e-8)
    ).item()


@pytest.mark.parametrize(
    "dims_key,K,lens,with_init",
    [
        ("super_tp2", 256, [255, 256, 257], False),
        ("super_tp2", 256, [300, 100, 512], True),
        ("nano_tp1", 256, [128, 700, 228], True),
        ("super_tp2", 128, [127, 128, 129, 383], True),
        ("super_tp1", 128, [512, 512], False),
    ],
)
def test_chain_vs_token_recurrence(dims_key, K, lens, with_init):
    """End-to-end prefill chain against the per-token FP32 oracle.

    Covers cold and warm (initial-state) prefixes, K-1/K/K+1 lengths, a
    request spanning several chunks, and tracking points both on a chunk
    boundary and inside a chunk.

    The SSD decomposition (BF16 dots against an FP32 recurrence) matches
    the oracle in energy: the SGLang baseline chain shows the same
    per-element deviations on near-zero outputs under strong decay, so the
    oracle comparison is an RMS-ratio bound with the outlier fraction
    recorded, plus a direct agreement check against the baseline chain.
    """
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_scan_fwd, impl)
    case = make_case(dims_key, lens, K, seed=5, with_init=with_init)
    if with_init:
        # Keep the initial state visible at the tracking points.
        case["A"].mul_(0.02)
        case["dA_cumsum"], case["dt"] = _chunk_cumsum(
            case["dt_tok"], case["A"], K, dt_bias=case["dt_bias"]
        )
    ref_out, ref_final, states_at = token_recurrence(case)
    out, varlen_states, chain_states = chain(case, impl)

    rms_out = _rms_ratio(out, ref_out)
    rms_final = _rms_ratio(varlen_states, ref_final)
    # Outlier bookkeeping against the elementwise tolerance.
    delta = (out.float() - ref_out.float()).abs()
    tol = 5e-2 + 5e-2 * ref_out.float().abs()
    frac_bad = (delta > tol).float().mean().item()
    print(
        f"chain rms: out={rms_out:.2e} final={rms_final:.2e} "
        f"outlier_frac={frac_bad:.2e}"
    )
    assert rms_out < 5e-2, f"chain output RMS ratio {rms_out}"
    assert rms_final < 5e-2, f"final-state RMS ratio {rms_final}"

    # Direct agreement with the retained-baseline chain on the same inputs
    # (only the three replaced kernels differ). The baseline's chunk scan
    # does not compile under triton-ascend in the HAS_INITSTATES branch
    # (prev_states_ptr type rebinding), so warm-prefix cases compare
    # against the token oracle only.
    if case["init"] is None:
        sglang_combined = pytest.importorskip(
            "sglang.kernels.ops.mamba.triton_ops.ssd_combined",
        )._mamba_chunk_scan_combined_fwd
        baseline_out = torch.empty_like(case["x"])
        sglang_combined(
            case["x"],
            case["dt_tok"],
            case["A"],
            case["B"],
            case["C"],
            K,
            D=None,
            z=None,
            dt_bias=case["dt_bias"],
            initial_states=None,
            seq_idx=case["seq_idx"],
            chunk_indices=case["chunk_indices"],
            chunk_offsets=case["chunk_offsets"],
            cu_seqlens=case["cu"],
            dt_softplus=True,
            out=baseline_out,
        )
        rms_baseline = _rms_ratio(out, baseline_out)
        print(f"chain vs baseline rms: {rms_baseline:.2e}")
        assert rms_baseline < 1e-2, f"baseline agreement RMS ratio {rms_baseline}"
    else:
        print(
            "baseline comparison skipped: triton-ascend cannot compile "
            "the baseline scan with initial states"
        )

    # Tracking points on the first request that spans a chunk boundary:
    # one exactly on a chunk boundary, one mid-chunk.
    r = next(idx for idx, ln in enumerate(lens) if ln > K)
    start = int(case["cu"][r])
    pos_boundary = (start // K + 1) * K - 1
    pos_inside = start + K // 2
    bounds = [start, pos_boundary + 1, start, pos_inside + 1]
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen

    track_init = None
    if case["init"] is not None:
        initial = case["init"][r]
        track_init = torch.stack((initial, torch.zeros_like(initial), initial))
    track = ssd_chunk_state_varlen(
        case["B"].squeeze(0),
        case["x"].squeeze(0),
        case["dt"].squeeze(0),
        case["dA_cumsum"].squeeze(0),
        torch.tensor(bounds, dtype=torch.int32, device="npu"),
        chain_states.squeeze(0),
        initial_states=track_init,
        impl=impl,
    )[::2]
    for i, pos in enumerate((pos_boundary, pos_inside)):
        rms_track = _rms_ratio(track[i], states_at[pos])
        print(f"track[{i}] rms: {rms_track:.2e}")
        assert rms_track < 5e-2, f"tracking-point RMS ratio {rms_track}"


@pytest.mark.parametrize(
    "warm,strided_metadata",
    [(False, False), (True, False), (True, True)],
)
def test_packed_scan_with_padded_output(warm, strided_metadata):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_scan_fwd, impl, impl_ref)
    device = "npu"
    x = torch.ones(1, 66, 2, 32, device=device, dtype=BF16)
    C = torch.ones(1, 66, 1, 16, device=device, dtype=BF16)
    cb = torch.zeros(1, 2, 1, 64, 64, device=device, dtype=FP32)
    dt = torch.zeros(1, 2, 2, 64, device=device, dtype=FP32)
    states = torch.ones(1, 2, 2, 32, 16, device=device, dtype=BF16)
    init = None
    if warm:
        init = torch.ones(2, 2, 32, 16, device=device, dtype=FP32)
        init[1].fill_(2)
    else:
        states[:, 0].zero_()
    seq_idx = torch.ones(1, 66, device=device, dtype=torch.int32)
    seq_idx[:, 0].zero_()
    chunk_indices = torch.tensor([0, 0, 1], device=device, dtype=torch.int32)
    chunk_offsets = torch.tensor([0, 1, 0], device=device, dtype=torch.int32)
    if strided_metadata:
        chunk_indices = chunk_indices.repeat_interleave(2)[::2]
        chunk_offsets = chunk_offsets.repeat_interleave(2)[::2]
        assert not chunk_indices.is_contiguous() and not chunk_offsets.is_contiguous()
    expected = torch.full_like(x, 32 if warm else 0)
    if warm:
        expected[:, 0].fill_(16)
    expected[:, 64:].fill_(16)
    expected_gated = (expected.float() * torch.sigmoid(torch.ones_like(x).float())).to(
        BF16
    )

    for backend in (impl, impl_ref):
        backing = torch.full((1, 66, 2, 40), -99, device=device, dtype=BF16)
        out = backing[..., :32]
        out_x = ssd_chunk_scan_fwd(
            cb,
            x,
            dt,
            dt,
            C,
            states,
            z=x,
            seq_idx=seq_idx,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            initial_states=init,
            out=out,
            impl=backend,
        )
        assert torch.equal(out_x, expected)
        torch.testing.assert_close(out, expected_gated, rtol=1e-2, atol=0)
        assert torch.equal(backing[..., 32:], torch.full_like(backing[..., 32:], -99))


@pytest.mark.parametrize("empty_request", [False, True])
def test_warm_packed_scan_uses_seq_idx_with_gap(empty_request):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_scan_fwd, impl, impl_ref)
    device = "npu"
    x = torch.ones(1, 130, 2, 32, device=device, dtype=BF16)
    C = torch.ones(1, 130, 1, 16, device=device, dtype=BF16)
    cb = torch.zeros(1, 3, 1, 64, 64, device=device, dtype=FP32)
    dt = torch.zeros(1, 2, 3, 64, device=device, dtype=FP32)
    dA = torch.zeros_like(dt)
    dA[:, :, 0].fill_(math.log(0.5))
    states = torch.ones(1, 3, 2, 32, 16, device=device, dtype=BF16)
    states[:, 1].fill_(3)
    states[:, 2].fill_(5)
    # The empty request has an initial-state slot and no token label.
    seq_idx = torch.empty((1, 130), device=device, dtype=torch.int32)
    seq_idx[:, 0] = 0
    seq_idx[:, 1:128] = 2 if empty_request else 1
    seq_idx[:, 128:] = 3 if empty_request else 2
    initial_values = [1, 9, 2, 4] if empty_request else [1, 2, 4]
    initial_states = (
        torch.tensor(initial_values, device=device, dtype=BF16)
        .view(-1, 1, 1, 1)
        .expand(-1, 2, 32, 16)
        .contiguous()
    )
    kwargs = dict(
        chunk_indices=torch.tensor([0, 0, 1, 2], device=device, dtype=torch.int32),
        chunk_offsets=torch.tensor([0, 1, 0, 0], device=device, dtype=torch.int32),
        initial_states=initial_states,
        seq_idx=seq_idx,
    )
    expected = torch.full_like(x, 32)
    expected[:, 0].fill_(8)
    expected[:, 64:128].fill_(48)
    expected[:, 128:].fill_(64)

    for backend in (impl, impl_ref):
        out = torch.full_like(x, -1)
        ssd_chunk_scan_fwd(cb, x, dt, dA, C, states, out=out, impl=backend, **kwargs)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        with pytest.raises(ValueError, match="packed initial_states requires seq_idx"):
            ssd_chunk_scan_fwd(
                cb,
                x,
                dt,
                dA,
                C,
                states,
                out=out,
                impl=backend,
                **dict(kwargs, seq_idx=None),
            )


@pytest.mark.parametrize("warm,dstate", [(False, 32), (False, 160), (True, 160)])
def test_packed_scan_request_start_and_state_tiles(warm, dstate):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_scan_fwd, impl, impl_ref)
    device = "npu"
    K, total = 256, 2 * 256 + 10
    x = torch.ones(1, total, 2, 32, device=device, dtype=BF16)
    C = torch.ones(1, total, 1, dstate, device=device, dtype=BF16)
    cb = torch.zeros(1, 3, 1, K, K, device=device, dtype=FP32)
    dt = torch.zeros(1, 2, 3, K, device=device, dtype=FP32)
    states = torch.ones(1, 3, 2, 32, dstate, device=device, dtype=BF16)
    initial_states = (
        torch.full((2, 2, 32, dstate), 2, device=device, dtype=BF16) if warm else None
    )
    # Request 1 starts inside a physical chunk and continues across a full chunk
    # and a short tail. Nonzero chunk-entry states expose accidental carryover.
    expected = torch.full_like(x, dstate)
    expected[:, 10:K].fill_(2 * dstate if warm else 0)
    seq_idx = torch.ones((1, total), device=device, dtype=torch.int32)
    seq_idx[:, :10] = 0
    kwargs = dict(
        chunk_indices=torch.tensor([0, 0, 1, 2], device=device, dtype=torch.int32),
        chunk_offsets=torch.tensor([0, 10, 0, 0], device=device, dtype=torch.int32),
        initial_states=initial_states,
        seq_idx=seq_idx,
    )
    for backend in (impl, impl_ref):
        out = torch.full_like(x, -1)
        ssd_chunk_scan_fwd(cb, x, dt, dt, C, states, out=out, impl=backend, **kwargs)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "output_shape,output_device,error",
    [
        ((1, 2, 2, 32), "npu", "out shape must match x"),
        ((1, 3, 2, 32), "cpu", "out must be on the same device as x"),
    ],
)
def test_scan_rejects_invalid_output_before_dispatch(
    monkeypatch, output_shape, output_device, error
):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state as operators

    require_test_impl(operators.ssd_chunk_scan_fwd, "auto")

    def unexpected_launch(**kwargs):
        pytest.fail("invalid output buffer reached the backend")

    monkeypatch.setattr(operators, "get_impl_by_name", lambda *_: unexpected_launch)
    x = torch.empty((1, 3, 2, 32), device="npu")
    out = torch.empty(output_shape, device=output_device)
    with pytest.raises(ValueError, match=error):
        operators.ssd_chunk_scan_fwd(None, x, None, None, None, None, out=out)


def test_cold_packed_scan_full_chunk_and_tail():
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_scan_fwd, impl)
    device = "npu"
    chunk_size = 128
    seqlen = chunk_size + 3
    x = torch.ones(2, seqlen, 2, 32, device=device, dtype=BF16)
    C = torch.ones(2, seqlen, 1, 16, device=device, dtype=BF16)
    cb = torch.eye(chunk_size, device=device, dtype=FP32).expand(2, 2, 1, -1, -1)
    dt = torch.ones(2, 2, 2, chunk_size, device=device, dtype=FP32)
    states = torch.ones(2, 2, 2, 32, 16, device=device, dtype=FP32)
    states[0, 1].fill_(2)
    states[1, 1].fill_(3)
    seq_idx = torch.zeros(2, seqlen, device=device, dtype=torch.int32)
    seq_idx[0, chunk_size - 1 : -1] = 1
    seq_idx[0, -1] = 2
    seq_idx[1].fill_(4)

    out = torch.full_like(x, -1)
    ssd_chunk_scan_fwd(
        cb, x, dt, torch.zeros_like(dt), C, states, seq_idx=seq_idx, out=out, impl=impl
    )

    expected = torch.ones_like(x)
    expected[0, : chunk_size - 1] = 17
    expected[0, chunk_size:-1] = 33
    expected[1, chunk_size:] = 49
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("strided_inputs", [False, True])
def test_varlen_tracking_bounds_and_mixed_state_dtypes(strided_inputs):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_state_varlen, impl, impl_ref)
    device = "npu"
    x = torch.ones(66, 2, 32, device=device, dtype=BF16)
    B = torch.ones(66, 1, 16, device=device, dtype=BF16)
    if strided_inputs:
        x = x.repeat_interleave(2, dim=-1)[..., ::2]
        B = B.repeat_interleave(2, dim=-1)[..., ::2]
        assert x.stride(-1) == B.stride(-1) == 2
    dt = torch.ones(2, 2, 64, device=device, dtype=FP32)
    dA = torch.zeros_like(dt)
    chunk_states = torch.ones(2, 2, 32, 16, device=device, dtype=BF16)
    initial_states = torch.full((5, 2, 32, 16), 2, device=device, dtype=FP32)
    bounds = torch.tensor([0, 1, 0, 1, 66, 66], device=device, dtype=torch.int32)
    expected = torch.tensor([3, 0, 3, 3, 0], device=device, dtype=BF16)

    for backend in (impl, impl_ref):
        result = ssd_chunk_state_varlen(
            B, x, dt, dA, bounds, chunk_states, initial_states, impl=backend
        )
        assert torch.equal(result, expected[:, None, None, None].expand_as(result))


@pytest.mark.parametrize("states_in_fp32", [False, True])
def test_chunk_state_output_contract(states_in_fp32):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_state_fwd, impl, impl_ref)
    case = make_case("nano_tp1", [2, 5], 128)
    x = case["x"].repeat_interleave(2, dim=-1)[..., ::2]
    B = case["B"].repeat_interleave(2, dim=-1)[..., ::2]
    args = (B, x, case["dt"], case["dA_cumsum"])
    expected = ssd_chunk_state_fwd(
        *args, seq_idx=case["seq_idx"], states_in_fp32=True, impl=impl_ref
    )

    allocated = ssd_chunk_state_fwd(
        *args, seq_idx=case["seq_idx"], states_in_fp32=states_in_fp32, impl=impl
    )
    torch.testing.assert_close(
        allocated,
        expected.to(FP32 if states_in_fp32 else BF16),
        atol=0.01 if states_in_fp32 else 0.125,
        rtol=0.005 if states_in_fp32 else 0.016,
    )
    provided = torch.empty_like(expected, dtype=BF16 if states_in_fp32 else FP32)
    returned = ssd_chunk_state_fwd(
        *args,
        seq_idx=case["seq_idx"],
        states=provided,
        states_in_fp32=states_in_fp32,
        impl=impl,
    )
    assert returned is provided
    torch.testing.assert_close(
        provided,
        expected.to(provided.dtype),
        atol=0.125 if states_in_fp32 else 0.01,
        rtol=0.016 if states_in_fp32 else 0.005,
    )


@pytest.mark.parametrize(
    "dtype,batch,seqlen,width,dstate,chunk_size",
    [
        (BF16, 1, 128, 16, 16, 64),
        (torch.float16, 2, 201, 80, 96, 96),
        (FP32, 1, 389, 80, 128, 128),
        (FP32, 1, 517, 80, 128, 256),
    ],
)
def test_chunk_state_strided_output(dtype, batch, seqlen, width, dstate, chunk_size):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_state_fwd, impl, impl_ref)
    device = "npu"
    chunks = (seqlen + chunk_size - 1) // chunk_size
    x = torch.ones(batch, seqlen, 4, width, dtype=dtype, device=device)
    B = torch.ones(batch, seqlen, 2, dstate, dtype=dtype, device=device)
    dt = torch.ones(batch, 4, chunks, chunk_size, dtype=FP32, device=device)
    if seqlen % chunk_size:
        dt[..., -1, seqlen % chunk_size :] = 0
    dA_cumsum = torch.zeros_like(dt)
    seq_idx = (torch.arange(seqlen, device=device) // 41).expand(batch, -1).int()
    expected = ssd_chunk_state_fwd(B, x, dt, dA_cumsum, seq_idx, impl=impl_ref)

    backing = torch.full(
        (batch, chunks, 4, width, dstate * 2), -17.0, dtype=FP32, device=device
    )
    states = backing[..., ::2]
    actual = ssd_chunk_state_fwd(B, x, dt, dA_cumsum, seq_idx, states, impl=impl)
    assert actual is states
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.all(backing[..., 1::2] == -17.0)


@pytest.mark.parametrize("residual", ["none", "head", "feature"])
def test_dense_warm_scan_uses_chunk_entry_states(residual):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_scan_fwd, impl, impl_ref)

    device = "npu"
    batch, heads, width, dstate = 2, 2, 32, 16
    chunk, seqlen = 128, 133
    x = torch.ones(batch, seqlen, heads, width * 2, device=device, dtype=BF16)[..., ::2]
    C = torch.ones(batch, seqlen, 1, dstate, device=device, dtype=BF16)
    cb = torch.zeros(batch, 2, 1, chunk, chunk, device=device, dtype=FP32)
    dt = torch.zeros(batch, heads, 2, chunk, device=device, dtype=FP32)
    dA = torch.full_like(dt, -0.25)
    entries = torch.arange(1, 5, device=device, dtype=FP32).reshape(batch, 2, 1, 1, 1)
    entries = entries.expand(batch, 2, heads, width, dstate).contiguous()
    initial = entries[:, 0].contiguous()
    D = z = None
    expected = (entries.sum(-1).repeat_interleave(chunk, dim=1)[:, :seqlen]) * math.exp(
        -0.25
    )
    if residual == "head":
        D = torch.tensor([1, 2], device=device, dtype=BF16)
        expected += D[None, None, :, None]
    elif residual == "feature":
        D = torch.linspace(0, 1, width * 2, device=device, dtype=BF16)[::2].expand(
            heads, -1
        )
        expected += D
    if D is not None:
        z = torch.full_like(x, 0.5)

    for backend in (impl, impl_ref):
        storage = torch.full(
            (batch, seqlen, heads, width + 16), -1, device=device, dtype=BF16
        )
        out = storage[..., :width]
        before_gate = ssd_chunk_scan_fwd(
            cb,
            x,
            dt,
            dA,
            C,
            entries,
            D=D,
            z=z,
            initial_states=initial,
            out=out,
            impl=backend,
        )
        if z is None:
            assert before_gate is None
            output_ref = expected
        else:
            torch.testing.assert_close(before_gate, expected.to(BF16), atol=0, rtol=0)
            output_ref = expected * (0.5 / (1 + math.exp(-0.5)))
        torch.testing.assert_close(out, output_ref.to(BF16), atol=0, rtol=0)
        assert torch.all(storage[..., width:] == -1)


@pytest.mark.parametrize("gated", [False, True])
def test_chunk_scan_strided_output_and_empty_metadata(gated):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_scan_fwd, impl)
    x = torch.ones((1, 65, 2, 32), dtype=BF16, device="npu")
    C = torch.ones((1, 65, 1, 16), dtype=BF16, device=x.device)
    cb = torch.zeros((1, 2, 1, 64, 64), dtype=FP32, device=x.device)
    dt = torch.zeros((1, 2, 2, 64), dtype=FP32, device=x.device)
    states = torch.ones((1, 2, 2, 32, 16), dtype=BF16, device=x.device)
    backing = torch.full((1, 65, 2, 64), -9, dtype=BF16, device=x.device)
    out = backing[..., ::2]
    expected = torch.empty_like(x)
    z = x if gated else None
    args = (cb, x, dt, dt, C, states)
    returned = ssd_chunk_scan_fwd(*args, z=z, out=out, impl=impl)
    ref = ssd_chunk_scan_fwd(*args, z=z, out=expected, impl=impl)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert (backing[..., 1::2] == -9).all().item()
    if gated:
        torch.testing.assert_close(returned, ref, atol=0, rtol=0)
    else:
        assert returned is None and ref is None

    empty = torch.empty(0, dtype=torch.int32, device=x.device)
    with pytest.raises(ValueError, match="nonempty packed scan"):
        ssd_chunk_scan_fwd(
            *args,
            seq_idx=torch.zeros((1, 65), dtype=torch.int32, device=x.device),
            chunk_indices=empty,
            chunk_offsets=empty,
            initial_states=states[0, :1],
            out=out,
            impl=impl,
        )


@pytest.mark.parametrize("heads,width,dstate", [(0, 16, 16), (1, 0, 16), (1, 16, 0)])
def test_varlen_empty_state_axes(heads, width, dstate):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen

    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_state_varlen, impl)
    device = "npu"
    x = torch.empty((7, heads, width), device=device)
    B = torch.empty((7, 1, dstate), device=device)
    dt = torch.ones((heads, 1, 8), device=device)
    bounds = torch.tensor([0, 3, 7], device=device)
    states = torch.empty((1, heads, width, dstate), device=device)
    actual = ssd_chunk_state_varlen(B, x, dt, dt, bounds, states, impl=impl)
    assert actual.shape == (2, heads, width, dstate)
    assert actual.device == x.device and actual.dtype == states.dtype


def test_chunk_state_masks_nonfinite_decay_of_another_request():
    from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_state_fwd, impl, impl_ref)
    device = "npu"
    x = torch.ones((1, 2, 1, 16), device=device, dtype=FP32)
    B = x.clone()
    dt = torch.ones((1, 1, 1, 2), device=device)
    dA = torch.tensor([[[[-float("inf"), 0.0]]]], device=device)
    labels = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    for backend in (impl, impl_ref):
        actual = ssd_chunk_state_fwd(B, x, dt, dA, labels, impl=backend)
        torch.testing.assert_close(actual, torch.ones_like(actual), atol=0, rtol=0)
