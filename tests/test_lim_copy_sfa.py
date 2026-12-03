"""Native full-visible LIM and split CopySFA across graph replay and request reuse."""

import math

import pytest
import torch


@pytest.mark.parametrize("graph_replay", [False, True])
@pytest.mark.parametrize("direct_plan", [False, True])
@pytest.mark.parametrize("capacity", [2048, 4096, 8192])
def test_lim_copy_sfa_partial_page_padding_and_request_reuse(
    graph_replay, direct_plan, capacity
):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU is required")

    from sgl_kernel_npu.operators.attention import (
        fused_scatter_copy_sparse_flash_attention_split,
    )
    from sgl_kernel_npu.operators.indexer import fused_lightning_indexer_manage
    from sgl_kernel_npu.sparsity_driven_kv_offload.fused_shm import (
        create_fused_shm_tensor,
        free_fused_shm,
    )

    device_id = torch.npu.current_device()
    device = torch.device("npu", device_id)
    dtype = torch.bfloat16
    batch_req_ids = [1, 2, 0]
    batch, heads, width, page_size = len(batch_req_ids), 32, 167936, 128
    req_ids = torch.tensor(batch_req_ids, dtype=torch.int32, device=device)
    page_count = width // page_size
    hbm_page_count = capacity // page_size
    logical_kv = torch.randn((2, width, 576), device="cpu").to(dtype)
    permutation = (torch.arange(page_count, device="cpu") * 17) % page_count

    try:
        host_ckv, _, ckv_ptr = create_fused_shm_tensor(
            (2, page_count, page_size, 512), dtype, device_id
        )
        host_rope, _, rope_ptr = create_fused_shm_tensor(
            (2, page_count, page_size, 64), dtype, device_id
        )
        logical_pages = logical_kv.view(2, page_count, page_size, 576)
        host_ckv[:, permutation] = logical_pages[..., :512]
        host_rope[:, permutation] = logical_pages[..., 512:]
        # The padded request owns the last HBM region and must leave it untouched.
        hbm_shape = (batch * hbm_page_count, page_size, 1)
        hbm_ckv = torch.full((*hbm_shape, 512), 19, dtype=dtype, device=device)
        hbm_rope = torch.full((*hbm_shape, 64), 19, dtype=dtype, device=device)
        hbm_order = torch.arange(hbm_page_count, device=device, dtype=torch.int32)
        hbm_block_table = (
            req_ids[:, None] * hbm_page_count + (hbm_order * 7) % hbm_page_count
        )
        host_request = torch.where(req_ids < 2, req_ids, 0)
        dram_block_table = (
            host_request[:, None] * page_count
            + permutation.to(device=device, dtype=torch.int32)
        ).contiguous()

        attention_query = torch.randn((batch, 8, 512), device=device, dtype=dtype)
        query_rope = torch.randn((batch, 8, 64), device=device, dtype=dtype)
        attention_out = torch.empty_like(attention_query)
        scale = 1 / math.sqrt(576)
        actual_q = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
        cache_tokens = (req_ids < 2).to(torch.int32) * capacity
        topk_src = torch.empty((batch, 2048), dtype=torch.int32, device=device)
        topk_dst = torch.empty_like(topk_src)
        topk_miss_counts = torch.empty_like(req_ids)
        plan_src = torch.empty((batch, capacity), dtype=torch.int32, device=device)
        plan_dst = torch.empty_like(plan_src)
        plan_counts = torch.empty_like(req_ids)
        query = torch.zeros(batch, heads, 128, dtype=dtype, device=device)
        query[..., 0] = 1
        key = torch.zeros(2 * width // 128, 128, 1, 128, dtype=dtype, device=device)
        table = torch.stack(
            [
                (
                    torch.arange(width // 128, dtype=torch.int32, device=device)
                    + req * (width // 128)
                    if req < 2
                    else torch.zeros(width // 128, dtype=torch.int32, device=device)
                )
                for req in batch_req_ids
            ]
        )
        lengths = torch.tensor([2049, 0, 4097], dtype=torch.int32, device=device)
        states = torch.tensor([-2, -3, -2], dtype=torch.int32, device=device)
        pool = torch.full((3, width), -1, dtype=torch.int32, device=device)
        ids = torch.full_like(topk_src, -1)
        slots = torch.full_like(ids, -1)
        topk_counts = torch.zeros_like(topk_miss_counts)
        miss_src = torch.full((batch, 32768), -1, dtype=torch.int32, device=device)
        miss_dst = torch.full_like(miss_src, -1)
        miss_counts = torch.zeros_like(topk_counts)

        selected_src, selected_dst, selected_topk_counts = (
            (ids, slots, topk_counts)
            if direct_plan
            else (topk_src, topk_dst, topk_miss_counts)
        )
        selected_miss_src, selected_miss_dst, selected_miss_counts = (
            (miss_src, miss_dst, miss_counts)
            if direct_plan
            else (plan_src, plan_dst, plan_counts)
        )

        def enqueue():
            fused_lightning_indexer_manage(
                torch.full((batch, heads), 1 / heads, dtype=dtype, device=device),
                query,
                key,
                table,
                actual_q,
                lengths,
                lengths,
                torch.full_like(lengths, capacity),
                states,
                req_ids,
                pool,
                ids,
                slots,
                topk_counts,
                miss_src,
                miss_dst,
                miss_counts,
            )
            valid = lengths > 0
            if direct_plan:
                # Keep the native 32768-wide rows contiguous at B > 1.
                topk_counts.masked_fill_(~valid, 0)
                miss_counts.masked_fill_(~valid, 0)
                ids.masked_fill_(~valid[:, None], -1)
            else:
                selected_src.copy_(torch.where(valid[:, None], ids, -1))
                selected_dst.copy_(torch.where(valid[:, None], slots, -1))
                selected_topk_counts.copy_(torch.where(valid, topk_counts, 0))
                selected_miss_src.copy_(
                    torch.where(valid[:, None], miss_src[:, :capacity], -1)
                )
                selected_miss_dst.copy_(
                    torch.where(valid[:, None], miss_dst[:, :capacity], -1)
                )
                selected_miss_counts.copy_(torch.where(valid, miss_counts, 0))
            fused_scatter_copy_sparse_flash_attention_split(
                attention_query,
                query_rope,
                hbm_ckv,
                hbm_rope,
                actual_q,
                lengths,
                cache_tokens,
                selected_src,
                selected_dst,
                selected_topk_counts,
                selected_miss_src,
                selected_miss_dst,
                selected_miss_counts,
                hbm_block_table,
                dram_block_table,
                ckv_ptr,
                attention_out,
                scale,
                full_visible=True,
                dram_rope_dev_ptr=rope_ptr,
            )

        def set_lengths(a, b, reset=False):
            lengths.copy_(torch.tensor([b, 0, a], dtype=torch.int32, device=device))
            key.view(2, width, 128)[..., 0] = -8
            for req, length in ((0, a), (1, b)):
                key.view(2, width, 128)[req, length - 2048 : length, 0] = 8
            states.copy_(
                torch.tensor(
                    [-2 if reset else -1, -3, -2 if reset else -1],
                    dtype=torch.int32,
                    device=device,
                )
            )

        set_lengths(2 * capacity + 1, capacity + 1, reset=True)
        enqueue()
        torch.npu.synchronize()
        graph = None
        if graph_replay:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                enqueue()
        for a, b, reset in (
            (capacity, capacity, True),
            (2 * capacity + 1, capacity + 1, True),
            (2 * capacity + 2, capacity + 2, False),
            (2 * capacity + 129, capacity + 129, False),
            (capacity + 10, capacity + 257, True),
            (163841, 163713, True),
            (163842, 163714, False),
        ):
            set_lengths(a, b, reset)
            graph.replay() if graph is not None else enqueue()
            torch.npu.synchronize()
            expected = {0: list(range(a - 2048, a)), 1: list(range(b - 2048, b))}
            physical = torch.cat((hbm_ckv.cpu(), hbm_rope.cpu()), dim=-1).view(
                -1, 128, 576
            )
            for row, req in ((0, 1), (2, 0)):
                assert set(selected_src[row].cpu().tolist()) == set(expected[req])
                # A cold C>K plan must publish all C payloads, not just K.
                count = selected_miss_counts[row].item()
                if reset:
                    assert count == capacity
                src = selected_miss_src[row, :count].cpu().long()
                dst = selected_miss_dst[row, :count].cpu().long()
                pages = hbm_block_table[row].cpu().long()[dst // 128]
                torch.testing.assert_close(
                    physical[pages, dst % 128],
                    logical_kv[req, src],
                    atol=0,
                    rtol=0,
                )
                for src, slot in zip(
                    selected_src[row].cpu().tolist(),
                    selected_dst[row].cpu().tolist(),
                ):
                    n = capacity // 128
                    page = req * n + ((slot // 128) * 7) % n
                    torch.testing.assert_close(
                        physical[page, slot % 128],
                        logical_kv[req, src],
                        atol=0,
                        rtol=0,
                    )
                selected = logical_kv[req, expected[req]].float()
                scores = (
                    attention_query[row].cpu().float() @ selected[:, :512].T
                    + query_rope[row].cpu().float() @ selected[:, 512:].T
                ) * scale
                reference = torch.softmax(scores, dim=-1) @ selected[:, :512]
                torch.testing.assert_close(
                    attention_out[row].cpu().float(), reference, atol=0.002, rtol=0.02
                )
            assert torch.count_nonzero(attention_out[1]) == 0
            assert selected_miss_counts[1] == 0
            if not direct_plan:
                assert selected_topk_counts[1] == 0
                for indices in (
                    selected_src,
                    selected_dst,
                    selected_miss_src,
                    selected_miss_dst,
                ):
                    assert torch.all(indices[1] == -1)
            assert torch.all(physical[2 * hbm_page_count :] == 19)
    finally:
        torch.npu.synchronize(device_id)
        free_fused_shm(device_id)
