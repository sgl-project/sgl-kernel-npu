"""LIM metadata correctness and replay using only the normal kernel wheel."""

import pytest
import torch

pytest.importorskip("torch_npu")
from sgl_kernel_npu.operators.indexer import (
    fused_lightning_indexer_manage,
    lightning_indexer,
)

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance


@pytest.fixture(autouse=True)
def require_lim_backend():
    require_test_impl(fused_lightning_indexer_manage, "auto")


@pytest.fixture(autouse=True)
def cpu_reference_device():
    with torch.device("cpu"):
        yield


def make_case(batch=1, heads=32, dtype=torch.bfloat16, source_capacity=8320):
    device = "npu"
    capacity, length = 4096, 8193
    query = torch.zeros(batch, heads, 128, dtype=dtype, device=device)
    query[..., 0] = 1
    weights = torch.full((batch, heads), 1 / heads, dtype=dtype, device=device)
    key = torch.zeros(source_capacity // 128, 128, 1, 128, dtype=dtype, device=device)
    table = torch.arange(
        source_capacity // 128, dtype=torch.int32, device=device
    ).repeat(batch, 1)

    def vector(value):
        return torch.full((batch,), value, dtype=torch.int32, device=device)

    pool = torch.full((batch, source_capacity), -1, dtype=torch.int32, device=device)
    ids = torch.empty(batch, 2048, dtype=torch.int32, device=device)
    misses = torch.empty(batch, 32768, dtype=torch.int32, device=device)
    args = [
        weights,
        query,
        key,
        table,
        torch.arange(1, batch + 1, dtype=torch.int32, device=device),
        vector(length),
        vector(length),
        vector(capacity),
        vector(-2),
        torch.arange(batch, dtype=torch.int32, device=device),
        pool,
        ids,
        torch.empty_like(ids),
        vector(0),
        misses,
        torch.empty_like(misses),
        vector(0),
    ]
    return args, torch.full((batch, capacity), -1, dtype=torch.int32)


def make_mtp_case(query_width, length, capacity, dtype=torch.bfloat16):
    source_capacity = (length + 127) // 128 * 128
    args, _ = make_case(dtype=dtype, source_capacity=source_capacity)
    device = args[1].device
    args[0] = args[0].expand(query_width, -1).contiguous()
    args[1] = args[1].expand(query_width, -1, -1).contiguous()
    args[4].fill_(query_width)
    args[5].fill_(length)
    args[6].fill_(length)
    args[7].fill_(capacity)
    args[11] = torch.empty(query_width, 2048, dtype=torch.int32, device=device)
    args[12] = torch.empty_like(args[11])
    args[13] = torch.zeros(query_width, dtype=torch.int32, device=device)
    return args


def set_hotset(args, offset):
    # Exactly K scores are positive, with a wide gap at the TopK boundary.
    # Their internal order is immaterial to the metadata/payload contract.
    keys = args[2].view(-1, 128)
    keys[:, 0] = -8
    keys[offset : offset + 2048, 0] = 8


def consume_plan(args, resident, offset):
    torch.npu.synchronize()
    ids, slots = args[11].cpu(), args[12].cpu()
    src, dst, counts = args[14].cpu(), args[15].cpu(), args[16].cpu()
    expected = torch.arange(offset, offset + 2048, dtype=torch.int32)
    for row in range(ids.shape[0]):
        count = int(counts[row])
        assert 0 <= count <= resident.shape[1]
        assert torch.all(
            (dst[row, :count] >= 0) & (dst[row, :count] < resident.shape[1])
        )
        assert dst[row, :count].unique().numel() == count
        resident[row, dst[row, :count].long()] = src[row, :count]
        torch.testing.assert_close(ids[row].sort().values, expected, rtol=0, atol=0)
        assert torch.all((slots[row] >= 0) & (slots[row] < resident.shape[1]))
        # The actual miss plan must reconstruct every returned source/slot pair.
        torch.testing.assert_close(
            resident[row, slots[row].long()], ids[row], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "length",
    [
        pytest.param(2048, id="exact-topk"),
        pytest.param(2049, id="first-token-over-topk", marks=pytest.mark.extra_checks),
        pytest.param(
            2175, id="one-before-page-boundary", marks=pytest.mark.extra_checks
        ),
        pytest.param(2176, id="page-boundary"),
        pytest.param(4097, id="partial-page"),
        pytest.param(32767, id="below-32k", marks=pytest.mark.extra_checks),
        pytest.param(32768, id="exact-32k", marks=pytest.mark.extra_checks),
        pytest.param(32769, id="above-32k", marks=pytest.mark.extra_checks),
        pytest.param(36864, id="long-decode"),
    ],
)
def test_q1_includes_partial_page_and_warm_new_token(length):
    source_capacity = max(8320, (length + 2 + 127) // 128 * 128)
    args, _ = make_case(batch=4, source_capacity=source_capacity)
    args[7].fill_(2048)
    resident = torch.full((4, 2048), -1, dtype=torch.int32)
    for step in range(3):
        visible = length + step
        args[5].fill_(visible)
        args[6].fill_(visible)
        set_hotset(args, visible - 2048)
        fused_lightning_indexer_manage(*args)
        consume_plan(args, resident, visible - 2048)
        args[8].fill_(-1)


@pytest.mark.parametrize("query_width", [1, 4], ids=["general", "q4"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_long_source_eviction_protects_kth_hit(query_width, dtype):
    # For row 0 and length 131200 the scan starts at chunk 198. It reaches
    # the high-ID hit before wrapping to the low-ID eviction candidates.
    protected = 1 << 17
    length = protected + 128
    incoming = length - query_width
    capacity = query_width * 2048
    args = make_mtp_case(query_width, length, capacity, dtype=dtype)
    keys = args[2].view(-1, 128)
    keys[:2046, 0] = 2
    keys[2046, 0] = 0.5
    keys[protected, 0] = 1
    keys[incoming, 0] = 2

    # Cold fill excludes the incoming token. Once visible to all routes, it
    # displaces source 2046 and makes the tagged 1.0 the K-th score.
    args[5].fill_(incoming)
    args[6].fill_(incoming)
    fused_lightning_indexer_manage(*args)
    assert args[16].item() == capacity
    protected_slot = args[10][0, protected].item()
    assert 0 <= protected_slot < capacity

    args[5].fill_(length)
    args[6].fill_(length)
    args[8].fill_(-1)
    fused_lightning_indexer_manage(*args)
    assert args[13].cpu().tolist() == [1] * query_width
    assert args[16].item() == 1
    assert args[14][0, 0].item() == incoming
    incoming_slot = args[15][0, 0].item()
    assert 0 <= incoming_slot < capacity
    assert incoming_slot != protected_slot
    assert args[10][0, incoming].item() == incoming_slot
    assert args[10][0, protected].item() == protected_slot
    ids, slots = args[11].cpu(), args[12].cpu()
    hit = ids == protected
    assert hit.sum(dim=1).tolist() == [1] * query_width
    assert (slots[hit] == protected_slot).all()


@pytest.mark.parametrize(
    "query_width",
    [
        pytest.param(1, id="decode"),
        pytest.param(2, id="mtp-two-routes"),
        pytest.param(3, id="mtp-three-routes"),
        pytest.param(4, id="mtp-four-routes"),
        pytest.param(5, id="mtp-five-routes", marks=pytest.mark.extra_checks),
        pytest.param(8, id="mtp-eight-routes", marks=pytest.mark.extra_checks),
        pytest.param(14, id="mtp-max-routes", marks=pytest.mark.extra_checks),
    ],
)
def test_mtp_causal_and_rewritten_residents(query_width):
    capacity = max(4096, query_width * 2048)
    length = max(16384, capacity + 128) + query_width
    args = make_mtp_case(query_width, length, capacity)
    resident = torch.full((capacity,), -1, dtype=torch.int32)
    keys = args[2].view(-1, 128)
    keys[:, 0] = -8
    keys[:2048, 0] = 1
    keys[length - query_width : length, 0] = 8

    for step in range(3):
        # Reuse the same logical positions after a rejected speculative draft.
        keys[length - query_width : length, 1] = step + 1
        fused_lightning_indexer_manage(*args)
        torch.npu.synchronize()
        ids = args[11].cpu()
        slots = args[12].cpu()
        count = args[16].item()
        sources = args[14].cpu()[0, :count]
        destinations = args[15].cpu()[0, :count]
        assert sources.unique().numel() == count
        assert destinations.unique().numel() == count
        resident[destinations.long()] = sources
        for route in range(query_width):
            visible = length - query_width + route + 1
            assert ids[route].unique().numel() == 2048
            assert torch.all(ids[route] < visible)
            assert set(range(length - query_width, visible)).issubset(
                set(ids[route].tolist())
            )
            assert torch.all((slots[route] >= 0) & (slots[route] < capacity))
            torch.testing.assert_close(
                resident[slots[route].long()], ids[route], rtol=0, atol=0
            )
        if step:
            # Every rewritten resident must be present in the copy plan.
            pool = args[10].cpu()[0]
            plan = dict(zip(sources.tolist(), destinations.tolist()))
            for source in range(length - query_width, length):
                slot = int(pool[source])
                if slot >= 0:
                    assert plan[source] == slot
        args[8].fill_(-1)


def test_mtp_large_steady_union_and_refresh():
    query_width = 8
    capacity = query_width * 2048
    length = 2 * capacity + 128 + query_width
    args = make_mtp_case(query_width, length, capacity)
    args[1].zero_()
    for route in range(query_width):
        args[1][route, :, route] = 1
    keys = args[2].view(-1, 128)
    keys[:, :query_width] = -8
    resident = torch.full((capacity,), -1, dtype=torch.int32)
    for step in range(2):
        keys[:, :query_width] = -8
        for route in range(query_width):
            start = step * capacity + route * 2048
            keys[start : start + 2048, route] = 8
        # Ensure each current speculative source is selected and stays resident.
        keys[length - query_width : length, :query_width] = 16
        fused_lightning_indexer_manage(*args)
        torch.npu.synchronize()
        count = args[16].item()
        sources = args[14].cpu()[0, :count]
        destinations = args[15].cpu()[0, :count]
        assert 0 <= count <= capacity
        assert sources.unique().numel() == count
        assert destinations.unique().numel() == count
        assert torch.all((destinations >= 0) & (destinations < capacity))
        resident[destinations.long()] = sources
        ids, slots = args[11].cpu(), args[12].cpu()
        for route in range(query_width):
            assert torch.all(ids[route] < length - query_width + route + 1)
            torch.testing.assert_close(
                resident[slots[route].long()], ids[route], rtol=0, atol=0
            )
        if step:
            assert count > 8192
            pool = args[10].cpu()[0]
            plan = dict(zip(sources.tolist(), destinations.tolist()))
            for source in range(length - query_width, length):
                slot = int(pool[source])
                if slot >= 0:
                    assert plan[source] == slot
        args[8].fill_(-1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("heads", [32, 64], ids=["32-heads", "64-heads"])
@pytest.mark.parametrize("batch", [1, 4], ids=["single-request", "four-requests"])
def test_cold_warm_miss_and_request_reuse(dtype, heads, batch):
    args, resident = make_case(batch, heads, dtype)
    set_hotset(args, 0)
    fused_lightning_indexer_manage(*args)
    consume_plan(args, resident, 0)
    args[8].fill_(-1)
    set_hotset(args, 4096)
    fused_lightning_indexer_manage(*args)
    consume_plan(args, resident, 4096)
    # Reuse the request row while retaining its previous encoded pool contents.
    args[8].fill_(-2)
    resident.fill_(-1)
    set_hotset(args, 2048)
    fused_lightning_indexer_manage(*args)
    consume_plan(args, resident, 2048)


@pytest.mark.parametrize(
    "length",
    [
        pytest.param(16385, id="partial-16k-page"),
        pytest.param(64000, id="serving-64k", marks=pytest.mark.extra_checks),
    ],
)
def test_q4_causal_topk_source_ids_match_lightning_indexer(length):
    width, topk = 4, 2048
    args = make_mtp_case(width, length, width * topk)
    keys = args[2].view(-1, 128)
    keys[:, 0] = -8
    keys[: topk - width, 0] = 16
    # Each newly visible draft token displaces one distinct low-scoring key.
    keys[topk - width : topk, 0] = torch.arange(1, width + 1, device=keys.device)
    keys[length - width : length, 0] = 32

    fused_lightning_indexer_manage(*args)
    li_result = lightning_indexer(
        args[1],
        args[2],
        args[0],
        block_table=args[3],
        actual_seq_lengths_query=args[4],
        actual_seq_lengths_key=args[5],
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
    )
    indices = li_result if isinstance(li_result, torch.Tensor) else li_result[0]
    # Compare logical positions per query. LIM can place misses before hits.
    torch.testing.assert_close(
        args[11].cpu().sort().values,
        indices.reshape(width, topk).cpu().sort().values,
        rtol=0,
        atol=0,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["auto", "torch_native"])
def test_offloaded_row_rejects_shorter_candidate_length(impl):
    args, _ = make_case()
    args[6].fill_(8192)
    fused_lightning_indexer_manage(*args, impl=impl)
    assert (args[11] == -1).all()
    assert (args[12] == -1).all()
    assert args[13].item() == args[16].item() == 0


def test_graph_replay_reads_current_state_and_keys():
    args, resident = make_case()
    set_hotset(args, 0)
    fused_lightning_indexer_manage(*args)  # warm the persistent tiling cache
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_lightning_indexer_manage(*args)
    args[10].fill_(-1)
    args[8].fill_(-2)
    graph.replay()
    consume_plan(args, resident, 0)
    args[8].fill_(-1)
    set_hotset(args, 4096)
    graph.replay()
    consume_plan(args, resident, 4096)


@pytest.mark.parametrize(
    "capacity", [2048, 4096], ids=["one-topk-budget", "two-topk-budget"]
)
def test_graph_non_offload_to_offload_reset(capacity):
    """Cold reset must not mistake identity metadata for populated resident KV."""
    args, _ = make_case()
    args[7].fill_(capacity)
    args[5].fill_(384)
    args[6].fill_(384)
    args[8].fill_(-3)
    set_hotset(args, 4096)
    fused_lightning_indexer_manage(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_lightning_indexer_manage(*args)

    resident = torch.full((1, capacity), -1, dtype=torch.int32)
    args[5].fill_(8193)
    args[6].fill_(8193)
    # SGLang records last_prefix=-1 for non-offload rows, so entry into the
    # sparse route uses -2. Native -1 instead assumes an existing resident map.
    args[8].fill_(-2)
    graph.replay()
    consume_plan(args, resident, 4096)

    # Repeat the lifecycle on the same captured addresses with a new hot set.
    args[5].fill_(384)
    args[6].fill_(384)
    args[8].fill_(-3)
    graph.replay()
    args[5].fill_(8193)
    args[6].fill_(8193)
    args[8].fill_(-2)
    set_hotset(args, 0)
    resident.fill_(-1)
    graph.replay()
    consume_plan(args, resident, 0)


@pytest.mark.extra_checks
def test_non_offload_short_row_and_invalid_dtype():
    args, _ = make_case()
    args[5].fill_(384)
    args[8].fill_(-3)
    fused_lightning_indexer_manage(*args)
    torch.npu.synchronize()
    ids, slots = args[11].cpu().view(-1), args[12].cpu().view(-1)
    valid = ids >= 0
    torch.testing.assert_close(
        ids[valid].sort().values, torch.arange(384, dtype=torch.int32)
    )
    torch.testing.assert_close(slots, ids)
    assert args[13].item() == args[16].item() == 0
    args[1] = args[1].float()
    with pytest.raises(RuntimeError, match="fp16 or bf16"):
        fused_lightning_indexer_manage(*args)


@pytest.mark.parametrize("state", [-2, -1], ids=["cold-fill", "steady-hit"])
def test_registered_lim_backends_select_the_same_resident_tokens(state):
    args, resident = make_case()
    set_hotset(args, 0)
    executor = make_executor(fused_lightning_indexer_manage, args)
    compare_reference = not get_skip_acc_check()
    if compare_reference:
        require_distinct_impls(
            fused_lightning_indexer_manage, executor.impl, executor.impl_ref
        )
        reference = [arg.clone() for arg in args]
    else:
        require_test_impl(fused_lightning_indexer_manage, executor.impl)

    if state == -1:
        executor()
        consume_plan(args, resident, 0)
    args[8].fill_(state)
    executor()
    consume_plan(args, resident, 0)
    if compare_reference:
        if state == -1:
            fused_lightning_indexer_manage(*reference, impl=executor.impl_ref)
        reference[8].fill_(state)
        fused_lightning_indexer_manage(*reference, impl=executor.impl_ref)
        assert_accuracy(args[11].sort().values, reference[11].sort().values)
        assert_accuracy(args[13], reference[13])
        assert_accuracy(args[16], reference[16])
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=True)


def test_fully_resident_q4_limiter_selects_only_topk():
    width, length = 4, 3072
    args = make_mtp_case(width, length, 0)
    device = args[1].device
    args[8].fill_(-3)
    set_hotset(args, 0)
    executor = make_executor(fused_lightning_indexer_manage, args)
    expected = torch.arange(2048, dtype=torch.int32, device=device).expand(width, -1)
    if not get_skip_acc_check():
        require_distinct_impls(
            fused_lightning_indexer_manage, executor.impl, executor.impl_ref
        )
        reference = [arg.clone() for arg in args]
        fused_lightning_indexer_manage(*reference, impl=executor.impl_ref)
        assert_accuracy(reference[11].sort().values, expected)
    executor()
    assert_accuracy(args[11].sort().values, expected)
    assert_accuracy(args[12], args[11])
    assert_accuracy(args[13], torch.zeros_like(args[13]))
    assert_accuracy(args[16], torch.zeros_like(args[16]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
