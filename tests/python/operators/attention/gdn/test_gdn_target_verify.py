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

KEY_DIM = 128
VALUE_DIM = 128
SCALE = KEY_DIM**-0.5
SENTINEL = -3.125


def generate_data(
    batch,
    steps,
    layout,
    gate_mode,
    scale_mode,
    state_dtype,
    *,
    heads=(16, 16, 32),
    key_dim=KEY_DIM,
    value_dim=VALUE_DIM,
    qk_scale=1.0,
    use_qk_l2norm=True,
    negative_initial=False,
    negative_snapshot=False,
    index_dtype=torch.int32,
    infer_gates=False,
    fused_gate_act=None,
    device="npu",
    seed_offset=0,
):
    generator = torch.Generator(device="cpu").manual_seed(
        20261227 + batch * 100 + steps + key_dim + seed_offset * 997
    )
    tokens = batch * steps
    h_q, h_k, h_v = heads

    def normal(shape, scale=1.0):
        return (
            torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
            * scale
        )

    packed_cpu = normal((tokens, (h_q + h_k) * key_dim + h_v * value_dim))
    packed_cpu[:, : (h_q + h_k) * key_dim] *= qk_scale
    packed_cpu = packed_cpu.to(torch.bfloat16)
    packed = packed_cpu.to(device)

    def unpack(tensor):
        q_t, k_t, v_t = tensor.split(
            (h_q * key_dim, h_k * key_dim, h_v * value_dim), dim=-1
        )
        return (
            q_t.reshape(1, tokens, h_q, key_dim),
            k_t.reshape(1, tokens, h_k, key_dim),
            v_t.reshape(1, tokens, h_v, value_dim),
        )

    q, k, v = unpack(packed)
    a_log_cpu = normal((h_v,), 0.2) - 0.5
    dt_bias_cpu = normal((h_v,), 0.1)
    raw_a_cpu = normal((tokens, h_v), 0.3)
    raw_b_cpu = normal((tokens, h_v), 0.5)

    if gate_mode == "preactivated":
        a_cpu = -a_log_cpu.exp().unsqueeze(0) * torch.nn.functional.softplus(
            raw_a_cpu + dt_bias_cpu.unsqueeze(0)
        )
        b_cpu = raw_b_cpu.sigmoid()
        a = a_cpu.to(device).unsqueeze(0)
        b = b_cpu.to(device).unsqueeze(0)
    else:
        assert gate_mode == "raw_softplus"
        a_cpu, b_cpu = raw_a_cpu.to(torch.bfloat16), raw_b_cpu.to(torch.bfloat16)
        packed_gate = torch.cat((a_cpu, b_cpu), dim=-1).to(device)
        a_s, b_s = packed_gate.split((h_v, h_v), dim=-1)
        a = a_s.unsqueeze(0)
        b = b_s.unsqueeze(0)
        if infer_gates:
            a, b = a.squeeze(0), b.squeeze(0)

    initial_cpu = normal((batch + 2, h_v, value_dim, key_dim), 0.05).to(state_dtype)
    if layout == "framework":
        initial = (
            initial_cpu.transpose(-1, -2).contiguous().to(device).transpose(-1, -2)
        )
        assert all(not tensor.is_contiguous() for tensor in (q, k, v))
        assert not initial.is_contiguous()
    else:
        q, k, v, a, b = (tensor.contiguous() for tensor in (q, k, v, a, b))
        initial = initial_cpu.to(device)
        assert all(tensor.is_contiguous() for tensor in (q, k, v, a, b, initial))

    initial_indices_cpu = torch.arange(batch, dtype=torch.int64, device="cpu").flip(0)
    snapshot_indices_cpu = torch.arange(
        1, batch + 1, dtype=torch.int64, device="cpu"
    ).flip(0)
    if negative_initial:
        initial_indices_cpu[0] = -1
    if negative_snapshot:
        snapshot_indices_cpu[0] = -1

    snapshots = torch.full(
        (batch + 2, steps, h_v, value_dim, key_dim),
        SENTINEL,
        dtype=state_dtype,
        device=device,
    )
    kwargs = dict(
        A_log=a_log_cpu.to(device),
        dt_bias=dt_bias_cpu.to(device),
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial,
        initial_state_indices=initial_indices_cpu.to(device=device, dtype=index_dtype),
        intermediate_states_buffer=snapshots,
        intermediate_state_indices=snapshot_indices_cpu.to(
            device=device, dtype=index_dtype
        ),
        cache_steps=steps,
        use_qk_l2norm=use_qk_l2norm,
    )
    if not infer_gates:
        kwargs["gates_are_preactivated"] = gate_mode == "preactivated"
    if scale_mode == "explicit":
        kwargs["scale"] = key_dim**-0.5
    if fused_gate_act is not None:
        z_cpu = normal((1, tokens, h_v, value_dim), 0.5).to(torch.bfloat16)
        nw_cpu = (1.0 + normal((value_dim,), 0.05)).to(torch.float32)
        if layout == "framework":
            z_pad = torch.cat((z_cpu, z_cpu), dim=-1).to(device)
            kwargs["z"] = z_pad[..., :value_dim]
            assert not kwargs["z"].is_contiguous()
        else:
            kwargs["z"] = z_cpu.to(device)
        kwargs["norm_weight"] = nw_cpu.to(device)
        kwargs["gate_act"] = fused_gate_act

    meta = dict(
        initial=initial_cpu,
        snapshot_indices=snapshot_indices_cpu,
        steps=steps,
    )
    return kwargs, meta


perf_shape = [(1, 4), (8, 4)]


def _reference(kwargs):
    from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify

    impl, impl_ref = get_test_impls()
    if get_skip_acc_check():
        return None
    require_distinct_impls(gdn_target_verify, impl, impl_ref)
    copied = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in kwargs.items()
    }
    if impl_ref == "torch_native":
        for key in ("v", "initial_state_source", "intermediate_states_buffer"):
            copied[key] = copied[key].float()
    output = gdn_target_verify(**copied, impl=impl_ref)
    indices = kwargs["intermediate_state_indices"].clamp_min(0).long()
    return output, copied["intermediate_states_buffer"][indices]


def _run_dut(**kwargs):
    from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify

    impl, _ = get_test_impls()
    return gdn_target_verify(**kwargs, impl=impl)


def _assert_close(actual, expected):
    tolerance = 8e-3 if actual.dtype == torch.bfloat16 else 2e-5
    actual_f = actual.float()
    expected_f = expected.to(device=actual.device, dtype=torch.float32)
    assert torch.isfinite(actual_f).all()
    assert torch.isfinite(expected_f).all()
    assert_accuracy(
        actual_f,
        expected_f,
        standard={"torch.float32": AccuracyStandard(tolerance, tolerance)},
    )


def _check_result(output, kwargs, meta, expected):
    if expected is None:
        return
    expected_output, expected_states = expected
    _assert_close(output, expected_output)
    actual_pool = kwargs["intermediate_states_buffer"].detach().cpu()
    valid_requests = meta["snapshot_indices"] >= 0
    written_slots = meta["snapshot_indices"][valid_requests]
    actual_states = actual_pool[written_slots]
    for step in range(meta["steps"]):
        _assert_close(actual_states[:, step], expected_states[valid_requests, step])
    torch.testing.assert_close(
        kwargs["initial_state_source"].detach().cpu(), meta["initial"], rtol=0, atol=0
    )
    unwritten_slots = torch.ones(actual_pool.shape[0], dtype=torch.bool, device="cpu")
    unwritten_slots[written_slots] = False
    assert torch.all(actual_pool[unwritten_slots] == SENTINEL)


@pytest.mark.parametrize(
    "batch,steps,layout,gate_mode,scale_mode,state_dtype,fused_gate_act",
    [
        pytest.param(
            1,
            4,
            "framework",
            "raw_softplus",
            "omitted",
            torch.float32,
            "silu",
            id="qwen35-b1-s4-silu",
        ),
        pytest.param(
            1,
            4,
            "framework",
            "raw_softplus",
            "omitted",
            torch.float32,
            "sigmoid",
            id="qwen4-b1-s4-sigmoid",
        ),
        pytest.param(
            8,
            4,
            "framework",
            "raw_softplus",
            "explicit",
            torch.float32,
            None,
            id="ungated-b8-s4-framework",
        ),
        pytest.param(
            8,
            4,
            "contiguous",
            "preactivated",
            "omitted",
            torch.float32,
            "sigmoid",
            id="preactivated-b8-s4-sigmoid",
        ),
        pytest.param(
            4,
            5,
            "framework",
            "raw_softplus",
            "omitted",
            torch.bfloat16,
            "silu",
            id="bf16-state-b4-s5-silu",
        ),
        pytest.param(
            4,
            6,
            "contiguous",
            "preactivated",
            "explicit",
            torch.bfloat16,
            None,
            id="bf16-state-b4-s6-ungated",
        ),
    ],
)
def test_gdn_target_verify(
    batch, steps, layout, gate_mode, scale_mode, state_dtype, fused_gate_act
):
    kwargs, meta = generate_data(
        batch,
        steps,
        layout,
        gate_mode,
        scale_mode,
        state_dtype,
        fused_gate_act=fused_gate_act,
    )
    expected = _reference(kwargs)
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    _check_result(output, kwargs, meta, expected)
    from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify

    executor = make_executor(
        gdn_target_verify, kwargs=kwargs, accuracy_checked=expected is not None
    )
    check_performance(
        executor,
        enable_perf=(batch, steps) in perf_shape
        and layout == "framework"
        and state_dtype == torch.float32,
    )


@pytest.mark.parametrize("qk_scale", [0.0, 1e-7], ids=["zero", "near-zero"])
@pytest.mark.parametrize(
    "fused_gate_act", [None, "sigmoid"], ids=["ungated", "sigmoid"]
)
def test_gdn_target_verify_small_norm(qk_scale, fused_gate_act):
    kwargs, meta = generate_data(
        4,
        4,
        "framework",
        "raw_softplus",
        "omitted",
        torch.float32,
        qk_scale=qk_scale,
        fused_gate_act=fused_gate_act,
    )
    expected = _reference(kwargs)
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    _check_result(output, kwargs, meta, expected)
    if qk_scale == 0.0:
        assert torch.count_nonzero(output).item() == 0


@pytest.mark.parametrize(
    "heads,key_dim,value_dim,fused_gate_act",
    [
        ((4, 4, 16), 64, 64, "silu"),
        ((4, 4, 16), 64, 64, None),
        ((2, 2, 4), 128, 128, "sigmoid"),
        ((2, 2, 4), 64, 72, "silu"),
        ((2, 2, 4), 64, 65, "sigmoid"),
        ((2, 2, 4), 256, 128, "silu"),
    ],
    ids=[
        "grouped-d64-silu",
        "grouped-d64-ungated",
        "small-heads-d128-sigmoid",
        "nonpow2-even-v72-silu",
        "odd-v65-postnorm-sigmoid",
        "k256-v128-postnorm-silu",
    ],
)
def test_gdn_target_verify_shapes_and_grouped_heads(
    heads, key_dim, value_dim, fused_gate_act
):
    kwargs, meta = generate_data(
        4,
        4,
        "framework",
        "raw_softplus",
        "explicit",
        torch.float32,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
        fused_gate_act=fused_gate_act,
    )
    expected = _reference(kwargs)
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    _check_result(output, kwargs, meta, expected)


def test_gdn_target_verify_empty_batch():
    kwargs, _ = generate_data(
        0,
        4,
        "contiguous",
        "raw_softplus",
        "omitted",
        torch.float32,
        heads=(2, 2, 4),
        key_dim=64,
        value_dim=64,
        fused_gate_act="sigmoid",
    )
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    assert output.shape == (1, 0, 4, 64)
    assert output.dtype == kwargs["v"].dtype


@pytest.mark.parametrize(
    "negative_initial,negative_snapshot",
    [(True, False), (False, True), (True, True)],
    ids=["zero-initial-state", "skip-snapshot", "both-negative"],
)
@pytest.mark.parametrize("fused_gate_act", [None, "silu"], ids=["ungated", "silu"])
def test_gdn_target_verify_negative_indices(
    negative_initial, negative_snapshot, fused_gate_act
):
    kwargs, meta = generate_data(
        4,
        4,
        "framework",
        "raw_softplus",
        "omitted",
        torch.float32,
        negative_initial=negative_initial,
        negative_snapshot=negative_snapshot,
        fused_gate_act=fused_gate_act,
    )
    expected = _reference(kwargs)
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    _check_result(output, kwargs, meta, expected)


def test_gdn_target_verify_int64_indices_and_no_l2norm():
    # Pre-normalized q/k (||k||_2 ~ O(1)) keeps the delta recurrence well-conditioned
    # when skipping in-kernel L2 normalization.
    kwargs, meta = generate_data(
        4,
        4,
        "contiguous",
        "preactivated",
        "explicit",
        torch.float32,
        qk_scale=KEY_DIM**-0.5,
        use_qk_l2norm=False,
        index_dtype=torch.int64,
        fused_gate_act="sigmoid",
    )
    kwargs["A_log"] = None
    kwargs["dt_bias"] = None
    expected = _reference(kwargs)
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    _check_result(output, kwargs, meta, expected)


@pytest.mark.parametrize("gate_mode", ["preactivated", "raw_softplus"])
def test_gdn_target_verify_inferred_gate_mode(gate_mode):
    kwargs, meta = generate_data(
        4,
        4,
        "framework",
        gate_mode,
        "omitted",
        torch.float32,
        infer_gates=True,
    )
    assert "gates_are_preactivated" not in kwargs
    expected = _reference(kwargs)
    output = _run_dut(**kwargs)
    torch.npu.synchronize()
    _check_result(output, kwargs, meta, expected)


def test_gdn_target_verify_pingpong_commit_equivalence():
    """Verify O(1) ping-pong multi-round speculative commit across accept_idx = 0..3."""
    from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify

    impl, impl_ref = get_test_impls()
    skip_acc = get_skip_acc_check()
    if not skip_acc:
        require_distinct_impls(gdn_target_verify, impl, impl_ref)
    steps = 4
    h_q, h_k, h_v, dim = 4, 4, 8, 128
    pool_dut = torch.zeros((2, steps, h_v, dim, dim), dtype=torch.float32, device="npu")
    pool_ref = torch.zeros_like(pool_dut)
    read_bank = 0
    read_slot = 0
    zero_idx = torch.zeros((1,), dtype=torch.int32, device="npu")

    for rd, accept_idx in enumerate((0, 1, 2, 3)):
        kwargs, _ = generate_data(
            1,
            steps,
            "contiguous",
            "raw_softplus",
            "omitted",
            torch.float32,
            heads=(h_q, h_k, h_v),
            fused_gate_act="sigmoid",
            seed_offset=rd + 1,
        )
        src_idx = torch.tensor([read_slot], dtype=torch.int32, device="npu")
        write_bank = 1 - read_bank
        base = {
            k: v
            for k, v in kwargs.items()
            if k
            not in (
                "initial_state_source",
                "initial_state_indices",
                "intermediate_states_buffer",
                "intermediate_state_indices",
            )
        }
        out_dut = gdn_target_verify(
            **base,
            initial_state_source=pool_dut[read_bank],
            initial_state_indices=src_idx,
            intermediate_states_buffer=pool_dut[write_bank].unsqueeze(0),
            intermediate_state_indices=zero_idx,
            impl=impl,
        )
        if not skip_acc:
            out_ref = gdn_target_verify(
                **base,
                initial_state_source=pool_ref[read_bank],
                initial_state_indices=src_idx,
                intermediate_states_buffer=pool_ref[write_bank].unsqueeze(0),
                intermediate_state_indices=zero_idx,
                impl=impl_ref,
            )
        torch.npu.synchronize()
        if not skip_acc:
            _assert_close(out_dut, out_ref)
            _assert_close(
                pool_dut[write_bank, accept_idx], pool_ref[write_bank, accept_idx]
            )
        read_bank = write_bank
        read_slot = accept_idx


@pytest.mark.parametrize("batch,steps", [(1, 4), (4, 4)])
@pytest.mark.parametrize("fused_gate_act", [None, "silu", "sigmoid"])
@pytest.mark.extra_checks
def test_gdn_target_verify_graph(batch, steps, fused_gate_act):
    kwargs, meta = generate_data(
        batch,
        steps,
        "framework",
        "raw_softplus",
        "omitted",
        torch.float32,
        fused_gate_act=fused_gate_act,
    )
    expected = _reference(kwargs)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(2):
            _run_dut(**kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        output = _run_dut(**kwargs)
    torch.npu.synchronize()
    for _ in range(2):
        output.fill_(float("nan"))
        kwargs["intermediate_states_buffer"].fill_(SENTINEL)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        _check_result(output, kwargs, meta, expected)
