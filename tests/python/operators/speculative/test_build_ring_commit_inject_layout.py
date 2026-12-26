import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shapes = [(8, 6, 256), (32, 6, 256)]


def generate_standard_test_data(
    bs,
    stride,
    ring_stride,
    *,
    dtype=torch.int32,
    include_negatives=True,
):
    req_pool_indices = (
        torch.arange(bs, dtype=dtype) * 2 + 1
        if bs > 0
        else torch.empty((0,), dtype=dtype)
    )
    prefix_vals = [
        -1,
        -ring_stride,
        -ring_stride - 1,
        0,
        ring_stride - 1,
        ring_stride,
        ring_stride + 1,
        2 * ring_stride + 5,
    ]
    if bs == 0:
        prefix_lens = torch.empty((0,), dtype=dtype)
        commit_lens = torch.empty((0,), dtype=dtype)
    else:
        if include_negatives:
            prefixes = [prefix_vals[i % len(prefix_vals)] for i in range(bs)]
        else:
            prefixes = [(i * 17 + ring_stride - 2) for i in range(bs)]
        prefix_lens = torch.tensor(prefixes, dtype=dtype)
        # Keep commit_lens[0..2] >= 1 so negative sentinel rows are NOT masked out.
        commit_pattern = [max(1, min(2, stride)), stride, stride + 2, 0, 1]
        commits = [
            commit_pattern[i % len(commit_pattern)] if stride > 0 else 0
            for i in range(bs)
        ]
        commit_lens = torch.tensor(commits, dtype=dtype)

    block_pos_offsets = torch.arange(max(stride + 2, 1), dtype=dtype)
    return {
        "req_pool_indices": req_pool_indices,
        "prefix_lens": prefix_lens,
        "block_pos_offsets": block_pos_offsets,
        "commit_lens": commit_lens,
        "stride": stride,
        "ring_stride": ring_stride,
    }


def generate_precomputed_test_data(bs, stride, ring_stride, *, dtype=torch.int64):
    std = generate_standard_test_data(bs, stride, ring_stride, dtype=dtype)
    if bs * stride == 0:
        positions = torch.empty((0,), dtype=dtype)
        state_slots = torch.empty((0,), dtype=dtype)
    else:
        positions = (
            std["prefix_lens"].unsqueeze(1) + std["block_pos_offsets"][:stride]
        ).reshape(-1)
        state_slots = (
            std["req_pool_indices"].view(-1, 1).expand(bs, stride).reshape(-1).clone()
        )
    return {
        "state_slots": state_slots,
        "positions": positions,
        "commit_lens": std["commit_lens"],
        "stride": stride,
        "ring_stride": ring_stride,
    }


@pytest.mark.parametrize(
    "bs,stride,ring_stride",
    [
        pytest.param(1, 6, 256, id="single-req"),
        pytest.param(8, 6, 256, id="dspark-b8-s6-r256"),
        pytest.param(32, 6, 256, id="dspark-b32-s6-r256"),
        pytest.param(64, 6, 128, id="multiblock-n384-r128"),
    ],
)
def test_build_ring_commit_inject_layout_standard(bs, stride, ring_stride):
    from sgl_kernel_npu.operators.speculative import (
        build_ring_commit_inject_layout_triton,
    )

    kwargs = generate_standard_test_data(bs, stride, ring_stride)
    executor = check_accuracy(build_ring_commit_inject_layout_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=(bs, stride, ring_stride) in perf_shapes)


@pytest.mark.parametrize(
    "bs,stride,ring_stride",
    [
        pytest.param(8, 6, 256, id="static-b8-s6-r256"),
        pytest.param(64, 6, 128, id="static-multiblock-n384-r128"),
    ],
)
def test_build_ring_commit_inject_layout_precomputed(bs, stride, ring_stride):
    from sgl_kernel_npu.operators.speculative import (
        build_ring_commit_inject_layout_triton,
    )

    kwargs = generate_precomputed_test_data(bs, stride, ring_stride)
    executor = check_accuracy(build_ring_commit_inject_layout_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
@pytest.mark.parametrize("mode", ["standard", "precomputed"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize(
    "bs,stride,ring_stride",
    [
        pytest.param(0, 6, 256, id="empty-batch"),
        pytest.param(4, 0, 256, id="zero-stride"),
        pytest.param(8, 4, 77, id="non-pow2-ring-stride"),
        pytest.param(64, 6, 192, id="multiblock-non-pow2-n384"),
    ],
)
def test_build_ring_commit_inject_layout_contract(
    backend, mode, dtype, bs, stride, ring_stride
):
    from sgl_kernel_npu.operators.speculative import (
        build_ring_commit_inject_layout_triton,
    )

    if mode == "standard":
        kwargs = generate_standard_test_data(bs, stride, ring_stride, dtype=dtype)
    else:
        kwargs = generate_precomputed_test_data(bs, stride, ring_stride, dtype=dtype)

    ref_inputs = {
        k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()
    }
    device = torch.get_default_device()
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()
    }

    expected = build_ring_commit_inject_layout_triton(**ref_inputs, impl="torch_native")
    actual = build_ring_commit_inject_layout_triton(**inputs, impl=backend)

    assert len(actual) == 2
    assert actual[0].dtype == torch.int32
    if mode == "standard":
        assert actual[1].dtype == torch.int64
    for out, ref in zip(actual, expected):
        assert out.device == inputs["commit_lens"].device
        assert torch.equal(out.cpu(), ref.cpu())


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
def test_build_ring_commit_inject_layout_non_contiguous(backend):
    from sgl_kernel_npu.operators.speculative import (
        build_ring_commit_inject_layout_triton,
    )

    device = torch.get_default_device()
    bs, stride, ring_stride = 10, 6, 77
    base = generate_standard_test_data(bs * 2, stride * 2, ring_stride)
    std_inputs = {
        "req_pool_indices": base["req_pool_indices"][::2].to(device),
        "prefix_lens": base["prefix_lens"][::2].to(device),
        "block_pos_offsets": base["block_pos_offsets"][::2].to(device),
        "commit_lens": base["commit_lens"][::2].to(device),
        "stride": stride,
        "ring_stride": ring_stride,
    }
    assert not std_inputs["prefix_lens"].is_contiguous()

    ref_std = build_ring_commit_inject_layout_triton(
        **{
            k: v.cpu() if isinstance(v, torch.Tensor) else v
            for k, v in std_inputs.items()
        },
        impl="torch_native",
    )
    got_std = build_ring_commit_inject_layout_triton(**std_inputs, impl=backend)
    for out, ref in zip(got_std, ref_std):
        assert torch.equal(out.cpu(), ref.cpu())

    n = bs * stride
    pos_wide = torch.arange(n * 2, dtype=torch.int64, device=device) - ring_stride - 1
    slot_wide = torch.arange(n * 2, dtype=torch.int64, device=device) % 16
    pre_inputs = {
        "state_slots": slot_wide[::2],
        "positions": pos_wide[::2],
        "commit_lens": std_inputs["commit_lens"],
        "stride": stride,
        "ring_stride": ring_stride,
    }
    assert not pre_inputs["positions"].is_contiguous()
    ref_pre = build_ring_commit_inject_layout_triton(
        **{
            k: v.cpu() if isinstance(v, torch.Tensor) else v
            for k, v in pre_inputs.items()
        },
        impl="torch_native",
    )
    got_pre = build_ring_commit_inject_layout_triton(**pre_inputs, impl=backend)
    for out, ref in zip(got_pre, ref_pre):
        assert torch.equal(out.cpu(), ref.cpu())


@pytest.mark.extra_checks
def test_build_ring_commit_inject_layout_npu_graph_replay():
    from sgl_kernel_npu.operators.speculative import (
        build_ring_commit_inject_layout_triton,
    )

    device = torch.get_default_device()
    if device.type != "npu":
        pytest.skip("NPUGraph test requires NPU device")

    bs, stride, ring_stride = 16, 6, 128
    # 1) Standard mode capture + replay
    d1 = generate_standard_test_data(bs, stride, ring_stride)
    req_pool = d1["req_pool_indices"].to(device)
    prefix = d1["prefix_lens"].to(device)
    offsets = d1["block_pos_offsets"].to(device)
    commit = d1["commit_lens"].to(device)

    # Warmup compile outside graph capture
    build_ring_commit_inject_layout_triton(
        req_pool_indices=req_pool,
        prefix_lens=prefix,
        block_pos_offsets=offsets,
        commit_lens=commit,
        stride=stride,
        ring_stride=ring_stride,
        impl="triton",
    )
    torch.npu.synchronize()

    stream = torch.npu.Stream()
    g_std = torch.npu.NPUGraph()
    with torch.npu.graph(g_std, stream=stream):
        got_swa, got_pos = build_ring_commit_inject_layout_triton(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=offsets,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
            impl="triton",
        )

    prefix.copy_(torch.arange(bs, dtype=prefix.dtype, device=device) * 19 - ring_stride)
    commit.copy_(torch.full((bs,), 4, dtype=commit.dtype, device=device))
    torch.npu.synchronize()
    g_std.replay()
    torch.npu.synchronize()

    ref_swa, ref_pos = build_ring_commit_inject_layout_triton(
        req_pool_indices=req_pool.cpu(),
        prefix_lens=prefix.cpu(),
        block_pos_offsets=offsets.cpu(),
        commit_lens=commit.cpu(),
        stride=stride,
        ring_stride=ring_stride,
        impl="torch_native",
    )
    assert torch.equal(got_swa.cpu(), ref_swa.cpu())
    assert torch.equal(got_pos.cpu(), ref_pos.cpu())

    # 2) Precomputed mode capture + replay
    d2 = generate_precomputed_test_data(bs, stride, ring_stride)
    slots = d2["state_slots"].to(device)
    positions = d2["positions"].to(device)
    commit2 = d2["commit_lens"].to(device)

    build_ring_commit_inject_layout_triton(
        state_slots=slots,
        positions=positions,
        commit_lens=commit2,
        stride=stride,
        ring_stride=ring_stride,
        impl="triton",
    )
    torch.npu.synchronize()

    g_pre = torch.npu.NPUGraph()
    with torch.npu.graph(g_pre, stream=stream):
        got_pre_swa, _ = build_ring_commit_inject_layout_triton(
            state_slots=slots,
            positions=positions,
            commit_lens=commit2,
            stride=stride,
            ring_stride=ring_stride,
            impl="triton",
        )

    positions.copy_(
        torch.arange(bs * stride, dtype=positions.dtype, device=device)
        - ring_stride
        - 1
    )
    commit2.copy_(torch.full((bs,), 3, dtype=commit2.dtype, device=device))
    torch.npu.synchronize()
    g_pre.replay()
    torch.npu.synchronize()

    ref_pre_swa, _ = build_ring_commit_inject_layout_triton(
        state_slots=slots.cpu(),
        positions=positions.cpu(),
        commit_lens=commit2.cpu(),
        stride=stride,
        ring_stride=ring_stride,
        impl="torch_native",
    )
    assert torch.equal(got_pre_swa.cpu(), ref_pre_swa.cpu())


@pytest.mark.extra_checks
def test_build_ring_commit_inject_layout_validation():
    from sgl_kernel_npu.operators.speculative import (
        build_ring_commit_inject_layout_triton,
    )

    device = torch.get_default_device()
    d = generate_standard_test_data(4, 6, 128)
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in d.items()
    }

    with pytest.raises(ValueError, match="ring_stride"):
        build_ring_commit_inject_layout_triton(
            **{**inputs, "ring_stride": 0}, impl="triton"
        )
    with pytest.raises(ValueError, match="stride"):
        build_ring_commit_inject_layout_triton(
            **{**inputs, "stride": -1}, impl="triton"
        )
    with pytest.raises(ValueError, match="block_pos_offsets"):
        build_ring_commit_inject_layout_triton(
            **{**inputs, "block_pos_offsets": inputs["block_pos_offsets"][:2]},
            impl="triton",
        )
    with pytest.raises(ValueError, match="prefix_lens"):
        build_ring_commit_inject_layout_triton(
            **{**inputs, "prefix_lens": inputs["prefix_lens"][:2]},
            impl="triton",
        )
