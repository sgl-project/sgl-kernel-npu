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
        # Exact FP8 values keep the FP32 score independent of reduction order.
        return torch.randint(-8, 9, shape, generator=rng, dtype=torch.int8).float() / 32

    def scales(*shape):
        return torch.randint(1, 4, shape, generator=rng).float() / 2

    query = index_values(rows, 32, 128)
    query[..., 0] = 0.75
    key = index_values(2 * tokens_per_request, 128)
    # Give the newest tokens of the long request a clear score above the cutoff.
    end = tokens_per_request + long_length
    key[end - width : end, 0] = 8
    return dict(
        query=query.to(torch.float8_e4m3fn),
        weights=scales(rows, 32).to(torch.bfloat16),
        key=key.to(torch.float8_e4m3fn).view(-1, _PAGE_SIZE, 1, 128),
        query_scale=scales(rows, 32),
        key_scale=scales(2 * tokens_per_request).view(-1, _PAGE_SIZE, 1),
        block_table=torch.arange(2 * pages, dtype=torch.int32).view(2, pages),
        query_ends=torch.tensor([width, rows], dtype=torch.int32),
        lengths=torch.tensor([short_length, long_length], dtype=torch.int32),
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


def _reference_topk(inputs, device_inputs, impl_ref):
    if get_skip_acc_check():
        return {}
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
    outputs = _make_lim_outputs(inputs, "cpu")
    fused_quant_lightning_indexer_manage_full_visible(
        **inputs, **outputs, impl=impl_ref
    )
    return {"LI": li.squeeze(1).tolist(), impl_ref: outputs["topk_sources"].tolist()}


def _assert_topk_matches_reference(
    inputs, row, request, selected, native_ids, visible, name
):
    native_ids = [source for source in native_ids if source >= 0]
    native = set(native_ids)
    assert len(native_ids) == len(native) == len(selected) and max(native) < visible
    if selected == native:
        return

    # Different IDs are legal only at the same BF16 cutoff score. Each request
    # owns consecutive pages, so logical source IDs index its half of the keys.
    candidates = sorted(selected | native)
    keys = inputs["key"].view(torch.int8).reshape(2, -1, 128)[request, candidates]
    query = inputs["query"][row].float()
    head_weights = inputs["weights"][row].float() * inputs["query_scale"][row]
    scores = (keys.view(torch.float8_e4m3fn).float() @ query.T).relu() @ head_weights
    scores *= inputs["key_scale"].view(2, -1)[request, candidates]
    # arch35 CAST_ROUND rounds nonnegative halfway scores up.
    sort_keys = (scores.contiguous().view(torch.int32) + 0x8000) >> 16
    by_source = dict(zip(candidates, sort_keys.tolist()))
    cutoff = min(by_source[source] for source in native)
    wrong = sorted(
        source for source in selected ^ native if by_source[source] != cutoff
    )
    assert (
        not wrong
    ), f"row {row} vs {name}: non-tied TopK IDs {wrong[:8]}, cutoff={cutoff:#06x}"


def _assert_topk(inputs, actual, references, width, *, expect_latest):
    lengths = inputs["lengths"].tolist()
    for row, ids in enumerate(actual.tolist()):
        request, route = divmod(row, width)
        visible = lengths[request] - width + route + 1
        k = min(_TOP_K, visible)
        selected = set(ids[:k])
        assert len(selected) == k and min(selected) >= 0 and max(selected) < visible
        assert all(source == -1 for source in ids[k:])
        if expect_latest and request == _CACHED_REQUEST:
            assert visible - 1 in selected
        for name, expected in references.items():
            _assert_topk_matches_reference(
                inputs, row, request, selected, expected[row], visible, name
            )


def _assert_copy_plan(outputs, resident, width, long_length):
    """Apply the published copies, then read each selected token from its slot."""
    bypass_count, count = outputs["miss_counts"].tolist()
    assert bypass_count == 0 and 0 <= count <= _CACHE_CAPACITY
    sources = outputs["miss_sources"][_CACHED_REQUEST, :count]
    slots = outputs["miss_slots"][_CACHED_REQUEST, :count]
    assert sources.unique().numel() == slots.unique().numel() == count
    assert ((sources >= 0) & (sources < long_length)).all()
    assert ((slots >= 0) & (slots < _CACHE_CAPACITY)).all()

    previous = resident.clone()
    resident[slots.long()] = sources
    assert resident.min() >= 0 and resident.unique().numel() == _CACHE_CAPACITY
    pool = outputs["slot_pool"]
    # Row 2 belongs to the cached request. The other rows must stay untouched.
    assert pool[[0, 1, 3]].eq(-1).all()
    assert (pool[2] >= 0).sum().item() == _CACHE_CAPACITY
    assert torch.equal(
        pool[2, resident.long()], torch.arange(_CACHE_CAPACITY, dtype=pool.dtype)
    )

    routes, route_slots = outputs["topk_sources"], outputs["topk_slots"]
    assert torch.equal(route_slots[:width], routes[:width])  # Passthrough request.
    cached_slots = route_slots[width:]
    assert ((cached_slots >= 0) & (cached_slots < _CACHE_CAPACITY)).all()
    assert torch.equal(resident[cached_slots.long()], routes[width:])

    previous_sources = set(previous.tolist()) - {-1}
    misses_by_query = [set(row) - previous_sources for row in routes[width:].tolist()]
    assert outputs["topk_miss_counts"][width:].tolist() == [
        len(misses) for misses in misses_by_query
    ]
    ordinary_misses = set().union(*misses_by_query)
    if previous_sources:
        # Steady plans append retained current tokens in source order for refresh.
        retained = resident[(resident == previous) & (resident >= long_length - width)]
        copies = sources.tolist()
        assert set(copies[: len(ordinary_misses)]) == ordinary_misses
        assert copies[len(ordinary_misses) :] == sorted(retained.tolist())
    return len(ordinary_misses)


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
def test_arch35_fused_lim_matches_torch_native_topk_and_resident_plan(
    arch35_device, width, short_length, long_length, graph
):
    """Compare TopK with standalone LI and the reference, then apply LIM's copy plan."""
    op = fused_quant_lightning_indexer_manage_full_visible
    impl, impl_ref = get_test_impls()
    require_test_impl(op, impl)
    if impl not in ("auto", "ascendc"):
        pytest.skip("The device test requires AscendC")
    if not get_skip_acc_check():
        require_distinct_impls(op, impl, impl_ref)

    inputs = _make_lim_inputs(width, short_length, long_length)
    device_inputs = {name: tensor.to(arch35_device) for name, tensor in inputs.items()}
    outputs = _make_lim_outputs(inputs, arch35_device)
    executor = make_executor(
        op, kwargs=device_inputs | outputs, impl=impl, impl_ref=impl_ref
    )
    run_lim = _capture_for_replay(executor) if graph else executor
    resident = torch.full((_CACHE_CAPACITY,), -1, dtype=torch.int32)

    def run_and_check(expected_topk, *, expect_latest=True):
        run_lim()
        observed = {name: tensor.cpu() for name, tensor in outputs.items()}
        _assert_topk(
            inputs,
            observed["topk_sources"],
            expected_topk,
            width,
            expect_latest=expect_latest,
        )
        return _assert_copy_plan(observed, resident, width, long_length)

    expected_topk = _reference_topk(inputs, device_inputs, impl_ref)
    run_and_check(expected_topk)  # Cold fill.
    assert outputs["miss_counts"][_CACHED_REQUEST].item() == _CACHE_CAPACITY

    device_inputs["request_state"][_CACHED_REQUEST] = _STEADY
    run_and_check(expected_topk)
    run_and_check(
        expected_topk
    )  # Repeating the query only refreshes its newest tokens.
    assert outputs["topk_miss_counts"][width:].eq(0).all()
    assert outputs["miss_counts"][_CACHED_REQUEST].item() == width

    # Update the captured buffer in place so graph replay sees the changed query.
    inputs["query"] = (-inputs["query"].float()).to(torch.float8_e4m3fn)
    device_inputs["query"].copy_(inputs["query"])
    expected_topk = _reference_topk(inputs, device_inputs, impl_ref)
    ordinary_misses = run_and_check(expected_topk, expect_latest=False)
    if long_length == _LONG_TAIL:
        assert ordinary_misses > 0

    if not graph:
        executor.accuracy_checked = bool(expected_topk)
        check_performance(executor, enable_perf=(width, long_length) in perf_shapes)
