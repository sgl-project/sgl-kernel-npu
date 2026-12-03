"""Causal full-length Q4 LIM coverage on arch22."""

import json

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("sgl_kernel_npu")

from sgl_kernel_npu.operators.indexer import fused_lightning_indexer_manage

CAPACITY = 12288
TOPK = 2048
ROUTES = 4
LENGTH = 16389


def _lim_case(length=LENGTH):
    device = torch.device("npu", torch.npu.current_device())
    source_capacity = (length + 127) // 128 * 128
    query = torch.zeros(ROUTES, 32, 128, dtype=torch.bfloat16, device=device)
    query[:, :, 0] = 1
    weights = torch.full((ROUTES, 32), 1 / 32, dtype=query.dtype, device=device)
    key = torch.zeros(
        source_capacity // 128, 128, 1, 128, dtype=query.dtype, device=device
    )
    key_flat = key.view(-1, 128)
    key_flat[:, 0] = -8
    key_flat[:TOPK, 0] = 4
    # Each query must select its newest causally visible token, including the
    # partial final page. Future rows score highest and must be excluded.
    key_flat[length - ROUTES : length, 0] = 16

    def vector(value):
        return torch.tensor([value], dtype=torch.int32, device=device)

    ids = torch.empty((ROUTES, TOPK), dtype=torch.int32, device=device)
    misses = torch.empty((1, 32768), dtype=torch.int32, device=device)
    return [
        weights,
        query,
        key,
        torch.arange(source_capacity // 128, dtype=torch.int32, device=device)[None],
        vector(ROUTES),
        vector(length),
        vector(length),
        vector(CAPACITY),
        vector(-2),
        vector(0),
        torch.full((1, source_capacity), -1, dtype=torch.int32, device=device),
        ids,
        torch.empty_like(ids),
        torch.empty(ROUTES, dtype=torch.int32, device=device),
        misses,
        torch.empty_like(misses),
        vector(0),
    ]


def _check_lim(args, resident, length=LENGTH):
    torch.npu.synchronize()
    sources, slots = args[11].cpu(), args[12].cpu()
    miss_sources, miss_slots, count = (
        args[14].cpu()[0],
        args[15].cpu()[0],
        int(args[16].item()),
    )
    assert 0 < count <= CAPACITY
    assert torch.all((miss_slots[:count] >= 0) & (miss_slots[:count] < CAPACITY))
    assert miss_slots[:count].unique().numel() == count
    resident[miss_slots[:count].long()] = miss_sources[:count]
    valid_slots = (slots >= 0) & (slots < CAPACITY)
    mismatches = int(
        (
            (resident[slots.clamp(0, CAPACITY - 1).long()] != sources) | ~valid_slots
        ).sum()
    )
    future = sum(
        int((sources[r] >= length - ROUTES + r + 1).sum()) for r in range(ROUTES)
    )
    print(
        "LIM_METRICS "
        + json.dumps(
            {
                "length": length,
                "queries": ROUTES,
                "selected": ROUTES * TOPK,
                "future_violations": future,
                "slot_payload_mismatches": mismatches,
                "miss_count": count,
            }
        )
    )
    for route in range(ROUTES):
        visible = length - ROUTES + route + 1
        assert sources[route].unique().numel() == TOPK
        assert torch.all((sources[route] >= 0) & (sources[route] < visible))
        # The score oracle has 2048 keys at 4 and each visible tail key at
        # 16; every other key scores -8. Equal-score ties within the prefix
        # are interchangeable, but including any -8 key is incorrect.
        assert torch.all((sources[route] < TOPK) | (sources[route] >= length - ROUTES))
        assert set(range(length - ROUTES, visible)).issubset(
            set(sources[route].tolist())
        )
        assert torch.all((slots[route] >= 0) & (slots[route] < CAPACITY))
        torch.testing.assert_close(
            resident[slots[route].long()], sources[route], rtol=0, atol=0
        )


def test_query_width_capability():
    assert torch.ops.npu.lim_full_visible_max_query_width() == 14


def test_lim_q4_c12288_rejects_truncated_offload_length():
    """Offloaded rows must select over the complete actual key length."""
    args = _lim_case()
    args[6].sub_(1)
    fused_lightning_indexer_manage(*args)
    torch.npu.synchronize()
    assert torch.all(args[11].cpu() == -1)
    assert int(args[16].item()) == 0


@pytest.mark.parametrize("length", [16384, 16385, 16389])
@pytest.mark.parametrize("graph", [False, True])
def test_lim_q4_c12288_causal_full_length_union(graph, length):
    args = _lim_case(length)
    resident = torch.full((CAPACITY,), -1, dtype=torch.int32)
    if graph:
        fused_lightning_indexer_manage(*args)
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph()
        with torch.npu.graph(capture):
            fused_lightning_indexer_manage(*args)
        args[8].fill_(-2)
        capture.replay()
    else:
        fused_lightning_indexer_manage(*args)
    _check_lim(args, resident, length)
    # Reusing the request after rejection must force a cold refill.
    args[8].fill_(-2)
    resident.fill_(-1)
    if graph:
        capture.replay()
    else:
        fused_lightning_indexer_manage(*args)
    _check_lim(args, resident, length)


@pytest.mark.parametrize("graph", [False, True])
def test_lim_q4_c12288_causal_steady_residency(graph):
    args = _lim_case()
    resident = torch.full((CAPACITY,), -1, dtype=torch.int32)
    fused_lightning_indexer_manage(*args)
    _check_lim(args, resident)
    cold_pool = args[10].clone()
    keys = args[2].view(-1, 128)
    keys[:, 0] = -8
    keys[14000 : 14000 + TOPK, 0] = 4
    keys[LENGTH - ROUTES : LENGTH, 0] = 16
    args[8].fill_(-1)
    if graph:
        capture = torch.npu.NPUGraph()
        with torch.npu.graph(capture):
            fused_lightning_indexer_manage(*args)
        args[10].copy_(cold_pool)
        capture.replay()
    else:
        fused_lightning_indexer_manage(*args)
    torch.npu.synchronize()
    sources = args[11].cpu()
    slots = args[12].cpu()
    count = int(args[16].item())
    assert 0 < count <= CAPACITY
    miss_sources, miss_slots = args[14].cpu()[0, :count], args[15].cpu()[0, :count]
    assert torch.all((miss_slots >= 0) & (miss_slots < CAPACITY))
    resident[miss_slots.long()] = miss_sources
    for route in range(ROUTES):
        visible = LENGTH - ROUTES + route + 1
        assert torch.all((sources[route] >= 0) & (sources[route] < visible))
        assert torch.all(
            ((sources[route] >= 14000) & (sources[route] < 14000 + TOPK))
            | (sources[route] >= LENGTH - ROUTES)
        )
        assert torch.all((slots[route] >= 0) & (slots[route] < CAPACITY))
        torch.testing.assert_close(
            resident[slots[route].long()], sources[route], rtol=0, atol=0
        )


@pytest.mark.parametrize("graph", [False, True])
def test_lim_q4_partial_chunk_preserves_live_batch_slot_ownership(graph):
    """A warm partial chunk must not admit an invalid slot-zero victim."""
    batch = 16
    length = 66817
    source_capacity = (length + 127) // 128 * 128
    cases = [_lim_case(length) for _ in range(batch)]
    args = [None] * 17
    for index in (0, 1, 2, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16):
        args[index] = torch.cat([case[index] for case in cases], dim=0)
    device = args[0].device
    pages = source_capacity // 128
    args[3] = torch.arange(batch * pages, dtype=torch.int32, device=device).view(
        batch, pages
    )
    args[4] = torch.arange(4, 4 * batch + 1, 4, dtype=torch.int32, device=device)
    args[9].copy_(torch.arange(1, batch + 1, dtype=torch.int32, device=device))
    args[10] = torch.full(
        (batch + 1, source_capacity), -1, dtype=torch.int32, device=device
    )
    keys = args[2].view(batch, source_capacity, 128)

    def configure(actual, state, tail_high):
        keys.zero_()
        if tail_high:
            keys[:, :, 0] = -8
            keys[:, :TOPK, 0] = 4
            keys[:, actual - ROUTES : actual, 0] = 16
        else:
            keys[:, :, 0] = 1
            keys[:, 14000 : 14000 + TOPK, 0] = 4
            keys[:, actual - ROUTES : actual, 0] = -8
        args[5].fill_(actual)
        args[6].fill_(actual)
        args[8].fill_(-2 if state == "cold" else -1)
        if state == "mixed":
            args[8][::2] = -2

    if graph:
        configure(65536, "cold", True)
        saved = args[10].clone()
        fused_lightning_indexer_manage(*args)
        torch.npu.synchronize()
        args[10].copy_(saved)
        capture = torch.npu.NPUGraph()
        with torch.npu.graph(capture):
            fused_lightning_indexer_manage(*args)
        torch.npu.synchronize()
        args[10].copy_(saved)

    steps = (
        (65536, "cold", True),
        (65536, "warm", True),
        (65537, "warm", True),
        (65537, "warm", False),
        (65537, "mixed", True),
        (65537, "warm", False),
    )
    for step, (actual, state, tail_high) in enumerate(steps):
        configure(actual, state, tail_high)
        before = args[10].cpu()
        if step:
            for row in range(1, batch + 1):
                resident = before[row][before[row] >= 0]
                assert resident.numel() == CAPACITY
                assert resident.unique().numel() == CAPACITY
        if graph:
            capture.replay()
        else:
            fused_lightning_indexer_manage(*args)
        torch.npu.synchronize()
        mapping = args[10].cpu()
        sources = args[11].cpu().reshape(batch, ROUTES, TOPK)
        slots = args[12].cpu().reshape(batch, ROUTES, TOPK)
        miss_sources, miss_slots = args[14].cpu(), args[15].cpu()
        counts = args[16].cpu().tolist()
        assert torch.equal(mapping[0], before[0])
        evicted_tail = retained_refresh = 0
        for row in range(batch):
            pool_row = row + 1
            resident = mapping[pool_row][mapping[pool_row] >= 0]
            assert resident.numel() == CAPACITY, (step, pool_row)
            assert resident.unique().numel() == CAPACITY, (step, pool_row)
            assert bool((resident < CAPACITY).all())
            count = counts[row]
            assert 0 <= count <= CAPACITY
            plan_sources = miss_sources[row, :count]
            plan_slots = miss_slots[row, :count]
            assert plan_sources.unique().numel() == count
            assert plan_slots.unique().numel() == count
            assert bool(((plan_sources >= 0) & (plan_sources < actual)).all())
            assert bool(((plan_slots >= 0) & (plan_slots < CAPACITY)).all())
            assert torch.equal(mapping[pool_row, plan_sources.long()], plan_slots)
            for route in range(ROUTES):
                selected = sources[row, route]
                visible = actual - ROUTES + route + 1
                assert selected.unique().numel() == TOPK
                assert bool(((selected >= 0) & (selected < visible)).all())
                assert bool(
                    ((slots[row, route] >= 0) & (slots[row, route] < CAPACITY)).all()
                )
                assert torch.equal(
                    mapping[pool_row, selected.long()], slots[row, route]
                )
                if tail_high:
                    assert bool(
                        ((selected < TOPK) | (selected >= actual - ROUTES)).all()
                    )
                    assert set(range(actual - ROUTES, visible)).issubset(
                        selected.tolist()
                    )
                else:
                    assert bool(((selected >= 14000) & (selected < 14000 + TOPK)).all())
            plan = set(zip(plan_sources.tolist(), plan_slots.tolist()))
            for source in range(actual - ROUTES, actual):
                old_slot = int(before[pool_row, source])
                new_slot = int(mapping[pool_row, source])
                if old_slot >= 0 and new_slot < 0:
                    evicted_tail += any(
                        s != source and slot == old_slot for s, slot in plan
                    )
                if (
                    old_slot >= 0
                    and new_slot == old_slot
                    and (source, old_slot) in plan
                ):
                    retained_refresh += 1
        if not tail_high:
            assert evicted_tail > 0, (step, "tail eviction was not exercised")
        if step == 1:
            assert retained_refresh > 0, "resident refresh was not exercised"


def test_lim_q4_steady_hits_include_rewritten_residents():
    args = _lim_case()
    resident = torch.full((CAPACITY,), -1, dtype=torch.int32)
    fused_lightning_indexer_manage(*args)
    _check_lim(args, resident)
    args[8].fill_(-1)
    fused_lightning_indexer_manage(*args)
    torch.npu.synchronize()
    count = int(args[16].item())
    assert count == ROUTES
    sources = args[14].cpu()[0, :count]
    slots = args[15].cpu()[0, :count]
    assert sorted(sources.tolist()) == list(range(LENGTH - ROUTES, LENGTH))
    assert slots.unique().numel() == ROUTES
    torch.testing.assert_close(resident[slots.long()], sources, rtol=0, atol=0)
