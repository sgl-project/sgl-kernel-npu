import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

MUTABLE_KWARGS = (
    "start_pos",
    "seqused",
    "actual_kv",
    "sparse_indices",
    "sparse_lengths",
    "swa_loc",
    "page_table",
)

perf_shapes = [(8, 4, 128, 256), (32, 4, 128, 256)]


def generate_test_data(
    bs,
    draft_width,
    window,
    ring,
    page_size,
    sparse_width,
    *,
    num_reqs=None,
    with_valid_from=True,
    input_dtype=torch.int32,
    sparse_3d=True,
    extra_capacity=0,
    page_cols=None,
    page_table_stride_pad=0,
):
    if num_reqs is None:
        num_reqs = bs
    t = bs * draft_width
    ring_pages = ring // page_size
    if page_cols is None:
        page_cols = ring_pages

    if bs == 0:
        seq_lens = torch.empty((0,), dtype=input_dtype)
        final_lens = torch.empty((0,), dtype=input_dtype)
        req_pool = torch.empty((0,), dtype=input_dtype)
        positions = torch.empty((0,), dtype=torch.int64)
    else:
        # Include zero-prefix, small-prefix, ring-wrap, and large-prefix rows.
        seq_pattern = [0, 3, window // 2, window, ring - 1, ring + 4, 2 * ring + 7]
        seqs = [
            seq_pattern[i % len(seq_pattern)] if i < num_reqs else 0 for i in range(bs)
        ]
        seq_lens = torch.tensor(seqs, dtype=input_dtype)
        final_lens = seq_lens + draft_width
        req_pool = torch.tensor(
            [(i * 3 + 1) % max(bs * 2, 4) for i in range(bs)], dtype=input_dtype
        )
        pos_2d = seq_lens.to(torch.int64).unsqueeze(1) + torch.arange(
            draft_width, dtype=torch.int64
        )
        positions = pos_2d.reshape(-1)
        if input_dtype == torch.int32:
            positions = positions.to(torch.int32)

    valid_from = None
    if with_valid_from:
        pool_cap = max(int(req_pool.max().item()) + 2, 8) if bs > 0 else 8
        vf_pattern = [0, 2, max(window - 3, 0), ring - 2, ring + 1]
        valid_from = torch.tensor(
            [vf_pattern[i % len(vf_pattern)] for i in range(pool_cap)],
            dtype=input_dtype,
        )

    cap_bs = bs + extra_capacity
    cap_t = t + extra_capacity * draft_width
    # Fill writable buffers with a sentinel to confirm active writes and
    # untouched padding / extra-capacity regions.
    start_pos = torch.full((cap_bs,), -7, dtype=torch.int32)
    seqused = torch.full((cap_bs,), -7, dtype=torch.int32)
    actual_kv = torch.full((cap_bs,), -7, dtype=torch.int32)
    if sparse_3d:
        sparse_indices = torch.full((cap_t, 1, sparse_width), -7, dtype=torch.int32)
        sparse_lengths = torch.full((cap_t, 1), -7, dtype=torch.int32)
    else:
        sparse_indices = torch.full((cap_t, sparse_width), -7, dtype=torch.int32)
        sparse_lengths = torch.full((cap_t,), -7, dtype=torch.int32)
    swa_loc = torch.full((cap_t,), -7, dtype=torch.int64)

    if page_table_stride_pad > 0:
        page_table_backing = torch.full(
            (cap_bs, page_cols + page_table_stride_pad), -7, dtype=torch.int32
        )
        page_table = page_table_backing[:, :page_cols]
    else:
        page_table = torch.full((cap_bs, page_cols), -7, dtype=torch.int32)

    return {
        "positions": positions,
        "seq_lens": seq_lens,
        "final_lens": final_lens,
        "req_pool": req_pool,
        "start_pos": start_pos,
        "seqused": seqused,
        "actual_kv": actual_kv,
        "sparse_indices": sparse_indices,
        "sparse_lengths": sparse_lengths,
        "swa_loc": swa_loc,
        "page_table": page_table,
        "num_reqs": num_reqs,
        "window": window,
        "draft_width": draft_width,
        "ring": ring,
        "page_size": page_size,
        "valid_from": valid_from,
    }


@pytest.mark.parametrize(
    "bs,draft_width,window,ring,page_size,sparse_width,num_reqs,with_valid_from",
    [
        pytest.param(1, 4, 8, 64, 16, 128, 1, True, id="single-req"),
        pytest.param(8, 4, 128, 256, 16, 256, 6, True, id="dspark-b8-partial-vf"),
        pytest.param(32, 4, 128, 256, 16, 256, 32, True, id="dspark-b32-full-vf"),
        pytest.param(8, 4, 64, 128, 16, 128, 8, False, id="dspark-b8-no-vf"),
    ],
)
def test_build_dspark_draft_metadata(
    bs, draft_width, window, ring, page_size, sparse_width, num_reqs, with_valid_from
):
    from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

    kwargs = generate_test_data(
        bs,
        draft_width,
        window,
        ring,
        page_size,
        sparse_width,
        num_reqs=num_reqs,
        with_valid_from=with_valid_from,
    )
    executor = check_accuracy(
        build_dspark_draft_metadata,
        kwargs=kwargs,
        mutable_kwargs=MUTABLE_KWARGS,
    )
    check_performance(
        executor,
        enable_perf=(bs, draft_width, window, sparse_width) in perf_shapes
        and with_valid_from,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
@pytest.mark.parametrize(
    "input_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
@pytest.mark.parametrize(
    "case_kwargs",
    [
        pytest.param(
            dict(
                bs=0,
                draft_width=4,
                window=8,
                ring=64,
                page_size=16,
                sparse_width=16,
                num_reqs=0,
            ),
            id="empty-batch",
        ),
        pytest.param(
            dict(
                bs=4,
                draft_width=4,
                window=8,
                ring=64,
                page_size=16,
                sparse_width=16,
                num_reqs=0,
            ),
            id="zero-active-reqs",
        ),
        pytest.param(
            dict(
                bs=4,
                draft_width=4,
                window=8,
                ring=64,
                page_size=16,
                sparse_width=12,
                num_reqs=3,
            ),
            id="unaligned-sparse-width",
        ),
        pytest.param(
            dict(
                bs=6,
                draft_width=4,
                window=16,
                ring=96,
                page_size=16,
                sparse_width=24,
                num_reqs=4,
                page_cols=10,
            ),
            id="non-pow2-ring-pages",
        ),
        pytest.param(
            dict(
                bs=4,
                draft_width=4,
                window=8,
                ring=64,
                page_size=16,
                sparse_width=16,
                num_reqs=3,
                sparse_3d=False,
                extra_capacity=2,
                page_table_stride_pad=4,
            ),
            id="2d-sparse-extra-cap-strided-pt",
        ),
    ],
)
def test_build_dspark_draft_metadata_contract(backend, input_dtype, case_kwargs):
    from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

    kwargs = generate_test_data(input_dtype=input_dtype, **case_kwargs)
    ref_kwargs = {
        k: v.clone().cpu() if isinstance(v, torch.Tensor) else v
        for k, v in kwargs.items()
    }
    device = torch.get_default_device()
    dev_kwargs = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            if k == "page_table" and not v.is_contiguous():
                # Preserve non-contiguous row stride on target device.
                backing = torch.full(
                    (v.shape[0], v.stride(0)), -7, dtype=v.dtype, device=device
                )
                backing[:, : v.shape[1]].copy_(v.to(device))
                dev_kwargs[k] = backing[:, : v.shape[1]]
            else:
                dev_kwargs[k] = v.to(device)
        else:
            dev_kwargs[k] = v

    build_dspark_draft_metadata(**ref_kwargs, impl="torch_native")
    out = build_dspark_draft_metadata(**dev_kwargs, impl=backend)
    assert out is None

    for name in MUTABLE_KWARGS:
        assert torch.equal(dev_kwargs[name].cpu(), ref_kwargs[name].cpu()), name


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
def test_build_dspark_draft_metadata_non_contiguous_inputs(backend):
    from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

    device = torch.get_default_device()
    bs, draft_width, window, ring, page_size, sparse_width = 6, 4, 16, 96, 16, 32
    base = generate_test_data(
        bs * 2,
        draft_width,
        window,
        ring,
        page_size,
        sparse_width,
        num_reqs=bs * 2,
        with_valid_from=True,
    )
    t = bs * draft_width
    # Strided read-only inputs.
    seq_lens = base["seq_lens"][::2].to(device)
    final_lens = base["final_lens"][::2].to(device)
    req_pool = base["req_pool"][::2].to(device)
    positions_2d = seq_lens.to(torch.int64).unsqueeze(1) + torch.arange(
        draft_width, dtype=torch.int64, device=device
    )
    pos_wide = torch.zeros((t * 2,), dtype=torch.int64, device=device)
    pos_wide[::2].copy_(positions_2d.reshape(-1))
    positions = pos_wide[::2]
    vf_wide = torch.zeros(
        (base["valid_from"].shape[0] * 2,), dtype=torch.int32, device=device
    )
    vf_wide[::2].copy_(base["valid_from"].to(device))
    valid_from = vf_wide[::2]
    assert not seq_lens.is_contiguous()
    assert not positions.is_contiguous()
    assert not valid_from.is_contiguous()

    out_bufs = generate_test_data(
        bs,
        draft_width,
        window,
        ring,
        page_size,
        sparse_width,
        num_reqs=4,
        page_table_stride_pad=3,
    )
    kwargs = {
        **out_bufs,
        "positions": positions,
        "seq_lens": seq_lens,
        "final_lens": final_lens,
        "req_pool": req_pool,
        "valid_from": valid_from,
    }
    ref_kwargs = {
        k: v.clone().cpu() if isinstance(v, torch.Tensor) else v
        for k, v in kwargs.items()
    }
    dev_kwargs = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            if k == "page_table" and not v.is_contiguous():
                backing = torch.full(
                    (v.shape[0], v.stride(0)), -7, dtype=v.dtype, device=device
                )
                backing[:, : v.shape[1]].copy_(v.to(device))
                dev_kwargs[k] = backing[:, : v.shape[1]]
            else:
                dev_kwargs[k] = v.to(device)
        else:
            dev_kwargs[k] = v

    build_dspark_draft_metadata(**ref_kwargs, impl="torch_native")
    build_dspark_draft_metadata(**dev_kwargs, impl=backend)
    for name in MUTABLE_KWARGS:
        assert torch.equal(dev_kwargs[name].cpu(), ref_kwargs[name].cpu()), name


@pytest.mark.extra_checks
def test_build_dspark_draft_metadata_npu_graph_replay():
    from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

    device = torch.get_default_device()
    if device.type != "npu":
        pytest.skip("NPUGraph test requires NPU device")

    bs, draft_width, window, ring, page_size, sparse_width = 4, 4, 8, 64, 16, 128
    kwargs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in generate_test_data(
            bs,
            draft_width,
            window,
            ring,
            page_size,
            sparse_width,
            num_reqs=bs,
            with_valid_from=True,
        ).items()
    }

    # Warmup compile outside graph capture.
    build_dspark_draft_metadata(**kwargs, impl="triton")
    torch.npu.synchronize()

    for name in MUTABLE_KWARGS:
        kwargs[name].fill_(-2)
    torch.npu.synchronize()

    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        build_dspark_draft_metadata(**kwargs, impl="triton")

    # Replay across changing active/padded slots (3 -> 4 -> 3).
    for seq_list, pool_list in (
        ([10, 68, 3, 0], [1, 2, 3, 0]),
        ([10, 68, 3, 20], [1, 2, 3, 4]),
        ([12, 70, 5, 0], [1, 2, 3, 0]),
    ):
        seq = torch.tensor(seq_list, dtype=kwargs["seq_lens"].dtype, device=device)
        kwargs["seq_lens"].copy_(seq)
        kwargs["final_lens"].copy_(seq + draft_width)
        pos = (
            seq.to(torch.int64).unsqueeze(1)
            + torch.arange(draft_width, dtype=torch.int64, device=device)
        ).reshape(-1)
        kwargs["positions"].copy_(pos.to(kwargs["positions"].dtype))
        kwargs["req_pool"].copy_(
            torch.tensor(pool_list, dtype=kwargs["req_pool"].dtype, device=device)
        )
        for name in MUTABLE_KWARGS:
            kwargs[name].fill_(-2)
        torch.npu.synchronize()

        graph.replay()
        torch.npu.synchronize()

        ref_kwargs = {
            k: v.clone().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in kwargs.items()
        }
        for name in MUTABLE_KWARGS:
            ref_kwargs[name].fill_(-2)
        build_dspark_draft_metadata(**ref_kwargs, impl="torch_native")
        for name in MUTABLE_KWARGS:
            assert torch.equal(kwargs[name].cpu(), ref_kwargs[name].cpu()), name


@pytest.mark.extra_checks
def test_build_dspark_draft_metadata_validation():
    from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

    device = torch.get_default_device()
    base = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in generate_test_data(4, 4, 8, 64, 16, 32).items()
    }

    with pytest.raises(ValueError, match="draft_width"):
        build_dspark_draft_metadata(**{**base, "draft_width": 0}, impl="triton")
    with pytest.raises(ValueError, match="window"):
        build_dspark_draft_metadata(**{**base, "window": -1}, impl="triton")
    with pytest.raises(ValueError, match="ring"):
        build_dspark_draft_metadata(**{**base, "ring": 0}, impl="triton")
    with pytest.raises(ValueError, match="divisible by page_size"):
        build_dspark_draft_metadata(**{**base, "ring": 65}, impl="triton")
    with pytest.raises(ValueError, match="num_reqs"):
        build_dspark_draft_metadata(**{**base, "num_reqs": 5}, impl="triton")
    with pytest.raises(ValueError, match="swa_loc"):
        build_dspark_draft_metadata(
            **{**base, "swa_loc": base["swa_loc"].to(torch.int32)}, impl="triton"
        )
    with pytest.raises(ValueError, match="start_pos"):
        build_dspark_draft_metadata(
            **{**base, "start_pos": base["start_pos"].to(torch.int64)}, impl="triton"
        )
    with pytest.raises(ValueError, match="sparse_indices"):
        build_dspark_draft_metadata(
            **{**base, "sparse_indices": base["sparse_indices"][:4]}, impl="triton"
        )
    with pytest.raises(ValueError, match="page_table"):
        build_dspark_draft_metadata(
            **{**base, "page_table": base["page_table"].transpose(0, 1)}, impl="triton"
        )
