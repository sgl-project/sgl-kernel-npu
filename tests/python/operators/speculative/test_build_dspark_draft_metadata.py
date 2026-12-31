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


def _to_device(kwargs, device):
    out = {}
    for k, v in kwargs.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
        elif k == "page_table" and not v.is_contiguous():
            # Preserve non-contiguous row stride on the target device.
            backing = torch.full(
                (v.shape[0], v.stride(0)), -7, dtype=v.dtype, device=device
            )
            backing[:, : v.shape[1]].copy_(v.to(device))
            out[k] = backing[:, : v.shape[1]]
        else:
            out[k] = v.to(device)
    return out


def _assert_matches_cpu_native(kwargs, backend):
    from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

    ref_kwargs = {
        k: v.clone().cpu() if isinstance(v, torch.Tensor) else v
        for k, v in kwargs.items()
    }
    dev_kwargs = _to_device(kwargs, torch.get_default_device())
    build_dspark_draft_metadata(**ref_kwargs, impl="torch_native")
    assert build_dspark_draft_metadata(**dev_kwargs, impl=backend) is None
    for name in MUTABLE_KWARGS:
        assert torch.equal(dev_kwargs[name].cpu(), ref_kwargs[name].cpu()), name


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
@pytest.mark.parametrize(
    "input_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
@pytest.mark.parametrize(
    "case_kwargs",
    [
        pytest.param(
            {
                "bs": 0,
                "draft_width": 4,
                "window": 8,
                "ring": 64,
                "page_size": 16,
                "sparse_width": 16,
                "num_reqs": 0,
            },
            id="empty-batch",
        ),
        pytest.param(
            {
                "bs": 4,
                "draft_width": 4,
                "window": 8,
                "ring": 64,
                "page_size": 16,
                "sparse_width": 16,
                "num_reqs": 0,
            },
            id="zero-active-reqs",
        ),
        pytest.param(
            {
                "bs": 4,
                "draft_width": 4,
                "window": 8,
                "ring": 64,
                "page_size": 16,
                "sparse_width": 12,
                "num_reqs": 3,
            },
            id="unaligned-sparse-width",
        ),
        pytest.param(
            {
                "bs": 6,
                "draft_width": 4,
                "window": 16,
                "ring": 96,
                "page_size": 16,
                "sparse_width": 24,
                "num_reqs": 4,
                "page_cols": 10,
            },
            id="non-pow2-ring-pages",
        ),
        pytest.param(
            {
                "bs": 4,
                "draft_width": 4,
                "window": 8,
                "ring": 64,
                "page_size": 16,
                "sparse_width": 16,
                "num_reqs": 3,
                "sparse_3d": False,
                "extra_capacity": 2,
                "page_table_stride_pad": 4,
            },
            id="2d-sparse-extra-cap-strided-pt",
        ),
        pytest.param(
            {
                "bs": 2,
                "draft_width": 4,
                "window": 1200,
                "ring": 2048,
                "page_size": 16,
                "sparse_width": 2500,
                "num_reqs": 2,
                "page_cols": 1500,
            },
            id="multi-tile-wide-cols",
        ),
    ],
)
def test_build_dspark_draft_metadata_contract(backend, input_dtype, case_kwargs):
    kwargs = generate_test_data(input_dtype=input_dtype, **case_kwargs)
    _assert_matches_cpu_native(kwargs, backend)


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
def test_build_dspark_draft_metadata_non_contiguous_inputs(backend):
    device = torch.get_default_device()
    bs, draft_width, window, ring, page_size, sparse_width = 6, 4, 16, 96, 16, 32
    base = generate_test_data(
        bs * 2, draft_width, window, ring, page_size, sparse_width
    )
    kwargs = _to_device(
        generate_test_data(
            bs, draft_width, window, ring, page_size, sparse_width, num_reqs=4
        ),
        device,
    )
    seq_lens = base["seq_lens"].to(device)[::2]
    positions = (
        seq_lens.to(torch.int64).unsqueeze(1)
        + torch.arange(draft_width, dtype=torch.int64, device=device)
    ).reshape(-1)
    pos_wide = torch.zeros((positions.numel() * 2,), dtype=torch.int64, device=device)
    pos_wide[::2].copy_(positions)
    vf_wide = torch.zeros(
        (base["valid_from"].numel() * 2,), dtype=torch.int32, device=device
    )
    vf_wide[::2].copy_(base["valid_from"].to(device))

    kwargs.update(
        positions=pos_wide[::2],
        seq_lens=seq_lens,
        final_lens=base["final_lens"].to(device)[::2],
        req_pool=base["req_pool"].to(device)[::2],
        valid_from=vf_wide[::2],
    )
    assert not kwargs["seq_lens"].is_contiguous()
    assert not kwargs["positions"].is_contiguous()
    assert not kwargs["valid_from"].is_contiguous()
    _assert_matches_cpu_native(kwargs, backend)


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
    with pytest.raises(ValueError, match="divisible by page_size"):
        build_dspark_draft_metadata(**{**base, "ring": 65}, impl="triton")
    with pytest.raises(ValueError, match="seq_lens, final_lens, and req_pool"):
        build_dspark_draft_metadata(
            **{**base, "final_lens": base["final_lens"][:2]}, impl="triton"
        )
    with pytest.raises(ValueError, match="sparse_indices"):
        build_dspark_draft_metadata(
            **{**base, "sparse_indices": base["sparse_indices"][:4]}, impl="triton"
        )
    with pytest.raises(ValueError, match="sparse_indices"):
        build_dspark_draft_metadata(
            **{
                **base,
                "sparse_indices": torch.zeros(
                    (16, 2, 32), dtype=torch.int32, device=device
                ),
            },
            impl="triton",
        )
    with pytest.raises(ValueError, match="start_pos"):
        build_dspark_draft_metadata(
            **{
                **base,
                "start_pos": torch.zeros(8, dtype=torch.int32, device=device)[::2],
            },
            impl="triton",
        )
    with pytest.raises(ValueError, match="page_table"):
        build_dspark_draft_metadata(
            **{**base, "page_table": base["page_table"].transpose(0, 1)}, impl="triton"
        )
    with pytest.raises(ValueError, match="input tensors"):
        build_dspark_draft_metadata(
            **{**base, "positions": base["positions"].to(torch.float32)}, impl="triton"
        )
    with pytest.raises(ValueError, match="output buffers"):
        build_dspark_draft_metadata(
            **{**base, "swa_loc": base["swa_loc"].to(torch.int32)}, impl="triton"
        )
    with pytest.raises(ValueError, match="W>=12"):
        build_dspark_draft_metadata(
            **{
                **base,
                "sparse_indices": torch.zeros(
                    (16, 1, 8), dtype=torch.int32, device=device
                ),
            },
            impl="triton",
        )
    with pytest.raises(ValueError, match="65535"):
        build_dspark_draft_metadata(
            **{
                **base,
                "positions": torch.zeros(65536, dtype=torch.int64, device=device),
            },
            impl="triton",
        )
