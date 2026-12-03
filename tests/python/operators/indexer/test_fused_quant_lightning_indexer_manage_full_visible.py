import pytest
import torch
from sgl_kernel_npu.operators.indexer import (
    fused_quant_lightning_indexer_manage_full_visible,
)

from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

_PAGE_SIZE = 128
_TOP_K = 2048
_CACHE_CAPACITY = 8192
_LONG_TAIL = 140242
_CACHED_REQUEST = 1
_PASSTHROUGH, _COLD_FILL, _STEADY = -3, -2, -1
perf_shapes = [(1, 8199), (4, 8199)]


@pytest.fixture
def arch35_device():
    import acl

    index = torch.npu.current_device()
    if acl.rt.get_device_info(index, 601) != (3510, 0):
        pytest.skip("arch35 required")
    with torch.device("cpu"):
        yield torch.device("npu", index)


def _make_lim_inputs(width, short_length, long_length):
    """Two requests share a batch. Only the long request uses the resident cache."""
    pages = (long_length + _PAGE_SIZE - 1) // _PAGE_SIZE
    tokens_per_request = pages * _PAGE_SIZE
    rows = 2 * width
    rng = torch.Generator().manual_seed(7409)

    def index_values(*shape):
        return torch.randint(-8, 9, shape, generator=rng, dtype=torch.int8).float() / 32

    def scales(*shape):
        return torch.randint(1, 4, shape, generator=rng).float() / 2

    lengths = (short_length, long_length)
    query = index_values(rows, 32, 128)
    query[..., :2] = torch.tensor([64.0, 0.0])
    key = index_values(2, tokens_per_request, 128)
    key[..., :2] = 0
    key_scale = scales(2, tokens_per_request)

    # Each query channel favors a different history window. The newest tokens
    # score highly in both. Distinct scales at each window's edge separate the
    # K-th score from the next one, so LI and LIM can compare token IDs directly.
    for keys, token_scales, length in zip(key, key_scale, lengths):
        history = length - width
        window = min(_TOP_K, history)
        for channel, start in enumerate((history - window, (history - window) // 2)):
            keys[start : start + window, channel] = 64
            edge = slice(start, start + width + 1)
            keys[edge, channel] = 4
            token_scales[edge] = torch.arange(1, width + 2)
        keys[history:length, :2] = 64

    return dict(
        query=query.to(torch.float8_e4m3fn),
        weights=scales(rows, 32).to(torch.bfloat16),
        key=key.to(torch.float8_e4m3fn).view(-1, _PAGE_SIZE, 1, 128),
        query_scale=scales(rows, 32),
        key_scale=key_scale.view(-1, _PAGE_SIZE, 1),
        block_table=torch.arange(2 * pages, dtype=torch.int32).view(2, pages),
        query_ends=torch.tensor([width, rows], dtype=torch.int32),
        lengths=torch.tensor(lengths, dtype=torch.int32),
        cache_tokens=torch.tensor([0, _CACHE_CAPACITY], dtype=torch.int32),
        request_state=torch.tensor([_PASSTHROUGH, _COLD_FILL], dtype=torch.int32),
        pool_entries=torch.tensor([1, 2], dtype=torch.int32),
    )


def _make_lim_outputs(inputs, device):
    rows = inputs["query"].size(0)
    batch, pages = inputs["block_table"].shape

    def empty(*shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    return dict(
        slot_pool=empty(batch + 2, pages * _PAGE_SIZE).fill_(-1),
        topk_sources=empty(rows, _TOP_K),
        topk_slots=empty(rows, _TOP_K),
        topk_miss_counts=empty(rows),
        miss_sources=empty(batch, 32768),
        miss_slots=empty(batch, 32768),
        miss_counts=empty(batch),
    )


def _li_topk(device_inputs):
    if get_skip_acc_check():
        return None
    from sgl_kernel_npu.operators.utils.cann import detect_cann_version

    if detect_cann_version().startswith("9.1."):
        # The CANN 9.1 adapter passes the compression ratio explicitly.
        from sgl_kernel_npu.operators.indexer import (
            quant_lightning_indexer,
            quant_lightning_indexer_metadata,
        )

        query = device_inputs["query"]
        key = device_inputs["key"]
        query_ends = device_inputs["query_ends"]
        quant_mode = 1  # FP8
        kwargs = dict(
            cu_seqlens_q=torch.cat((query_ends.new_zeros(1), query_ends)),
            seqused_k=device_inputs["lengths"],
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )
        metadata = quant_lightning_indexer_metadata(
            query.size(-2), key.size(-2), query.size(-1), _TOP_K, quant_mode, **kwargs
        )
        li, _ = quant_lightning_indexer(
            query,
            key,
            device_inputs["weights"].float(),
            device_inputs["query_scale"],
            device_inputs["key_scale"],
            _TOP_K,
            quant_mode,
            block_table=device_inputs["block_table"],
            metadata=metadata,
            **kwargs,
        )
        return li.squeeze(1).cpu()

    # Same standalone FP8 LI call as the unfused SGLang indexer.
    li = torch.ops.npu.npu_quant_lightning_indexer(
        query=device_inputs["query"],
        key=device_inputs["key"],
        weights=device_inputs["weights"],
        query_dequant_scale=device_inputs["query_scale"],
        key_dequant_scale=device_inputs["key_scale"],
        actual_seq_lengths_query=device_inputs["query_ends"],
        actual_seq_lengths_key=device_inputs["lengths"],
        block_table=device_inputs["block_table"],
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=_TOP_K,
        sparse_mode=3,
        query_quant_mode=0,
        key_quant_mode=0,
    )
    return li.squeeze(1).cpu()


def _assert_resident_plan(
    actual, reference, previous_pool, resident, width, long_length, steady
):
    """Apply the copies to an independent slot buffer, as the consumer would."""
    bypass_count, count = actual["miss_counts"].tolist()
    assert bypass_count == 0 and 0 <= count <= _CACHE_CAPACITY
    sources = actual["miss_sources"][_CACHED_REQUEST, :count]
    slots = actual["miss_slots"][_CACHED_REQUEST, :count]
    assert sources.unique().numel() == slots.unique().numel() == count
    assert ((sources >= 0) & (sources < long_length)).all()
    assert ((slots >= 0) & (slots < _CACHE_CAPACITY)).all()
    resident[slots.long()] = sources

    pool = actual["slot_pool"]
    assert pool[[0, 1, 3]].eq(-1).all()
    assert (pool[2] >= 0).sum().item() == _CACHE_CAPACITY
    assert resident.min() >= 0
    assert torch.equal(
        pool[2, resident.long()], torch.arange(_CACHE_CAPACITY, dtype=pool.dtype)
    )

    routes, route_slots = actual["topk_sources"], actual["topk_slots"]
    assert torch.equal(route_slots[:width], routes[:width])  # Passthrough request.
    cached_slots = route_slots[width:]
    assert ((cached_slots >= 0) & (cached_slots < _CACHE_CAPACITY)).all()
    assert torch.equal(resident[cached_slots.long()], routes[width:])

    if reference is None:
        return
    for name in ("miss_counts", "topk_miss_counts"):
        assert torch.equal(actual[name], reference[name]), name
    ref_sources = reference["miss_sources"][_CACHED_REQUEST, :count]
    cached_sources = routes[width:].long()
    if not steady:
        # Both cold plans must copy every selected source; fillers may differ.
        selected = set(cached_sources.flatten().tolist())
        assert selected <= set(sources.tolist()) and selected <= set(
            ref_sources.tolist()
        )
        return

    # Hits reuse their original slots. Only newly allocated slots may differ.
    hits = previous_pool[2, cached_sources] >= 0
    assert torch.equal(
        cached_slots[hits], reference["slot_pool"][2, cached_sources[hits]]
    )
    # All current tokens in this fixture stay selected, so they form the refresh suffix.
    ordinary = count - width
    assert ordinary >= 0
    assert torch.equal(
        sources[:ordinary].sort().values, ref_sources[:ordinary].sort().values
    )
    assert torch.equal(sources[ordinary:], ref_sources[ordinary:])
    assert torch.equal(
        slots[ordinary:], reference["miss_slots"][_CACHED_REQUEST, ordinary:count]
    )


def _capture_for_replay(executor):
    executor()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        executor()
    return graph.replay


@pytest.mark.parametrize("width", [1, 4], ids=["q1", "q4"])
@pytest.mark.parametrize(
    "short_length,long_length,graph",
    [
        pytest.param(16, 8199, False, id="steady-cache-eager"),
        # The last 978 entries exposed a 92-byte DMA transfer with the old padding.
        pytest.param(
            4097,
            _LONG_TAIL,
            False,
            id="long-tail-eager",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(4097, _LONG_TAIL, True, id="long-tail-graph-replay"),
    ],
)
def test_arch35_fused_lim_topk_and_resident_plan(
    arch35_device, width, short_length, long_length, graph
):
    """Compare TopK with standalone LI and the resident plan with the reference backend."""
    op = fused_quant_lightning_indexer_manage_full_visible
    impl, impl_ref = get_test_impls()
    require_test_impl(op, impl)
    if impl not in ("auto", "ascendc"):
        pytest.skip("The device test requires AscendC")
    check_accuracy = not get_skip_acc_check()
    if check_accuracy:
        require_distinct_impls(op, impl, impl_ref)

    inputs = _make_lim_inputs(width, short_length, long_length)
    device_inputs = {name: tensor.to(arch35_device) for name, tensor in inputs.items()}
    outputs = _make_lim_outputs(inputs, arch35_device)
    reference = _make_lim_outputs(inputs, "cpu") if check_accuracy else None
    executor = make_executor(
        op, kwargs=device_inputs | outputs, impl=impl, impl_ref=impl_ref
    )
    run_lim = _capture_for_replay(executor) if graph else executor
    resident = torch.full((_CACHE_CAPACITY,), -1, dtype=torch.int32)

    def run_and_check(li_topk):
        previous_pool = outputs["slot_pool"].cpu()
        if reference is not None:
            # Both planners start from the same resident map, even if their cold fillers differ.
            reference["slot_pool"].copy_(previous_pool)
            op(**inputs, **reference, impl=impl_ref)
        run_lim()
        actual = {name: tensor.cpu() for name, tensor in outputs.items()}
        if li_topk is not None:
            selected = actual["topk_sources"]
            assert torch.equal(selected < 0, li_topk < 0)
            assert torch.equal(selected.sort(dim=1).values, li_topk.sort(dim=1).values)
        steady = inputs["request_state"][_CACHED_REQUEST].item() == _STEADY
        _assert_resident_plan(
            actual, reference, previous_pool, resident, width, long_length, steady
        )

    li_topk = _li_topk(device_inputs)
    run_and_check(li_topk)  # Cold fill.
    assert outputs["miss_counts"][_CACHED_REQUEST].item() == _CACHE_CAPACITY

    inputs["request_state"][_CACHED_REQUEST] = _STEADY
    device_inputs["request_state"].copy_(inputs["request_state"])
    run_and_check(li_topk)
    # Repeating the query only refreshes the newest tokens.
    run_and_check(li_topk)
    assert outputs["topk_miss_counts"][width:].eq(0).all()
    assert outputs["miss_counts"][_CACHED_REQUEST].item() == width

    # Switch history windows in place so graph replay sees the changed query.
    query = inputs["query"].float()
    query[..., :2] = query[..., :2].flip(-1)
    inputs["query"] = query.to(torch.float8_e4m3fn)
    device_inputs["query"].copy_(inputs["query"])
    run_and_check(_li_topk(device_inputs))
    if long_length == _LONG_TAIL:
        assert outputs["miss_counts"][_CACHED_REQUEST].item() > width

    if not graph:
        executor.accuracy_checked = check_accuracy
        check_performance(executor, enable_perf=(width, long_length) in perf_shapes)
