"""Unit tests for Ascend 950 CCE QSA indexer & logical-to-physical superkernels."""

import pytest
import torch

import sgl_kernel_npu  # noqa: F401
from sgl_kernel_npu.operators.indexer import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_logical_to_physical,
)

pytestmark = pytest.mark.skipif(
    not (hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "qsa_logical_to_physical")),
    reason="CCE QSA indexer kernels not built on this host",
)


@pytest.mark.parametrize("tokens", [1, 4, 8, 37])
@pytest.mark.parametrize("num_q_heads,q_heads_padded", [(4, 4), (4, 8), (0, 0)])
@pytest.mark.parametrize("head_dim,rotary_dim", [(128, 64), (128, 128), (64, 64)])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("num_axes", [1, 3])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
def test_qsa_index_q_norm_rope_store_matches_reference(
    tokens, num_q_heads, q_heads_padded, head_dim, rotary_dim, is_neox, num_axes, cs_dtype
):
    torch.manual_seed(42)
    device = "npu"
    qk = torch.randn(tokens, (num_q_heads + 1) * head_dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.1
    cos_sin = torch.randn(512, rotary_dim, dtype=cs_dtype, device=device)
    half = rotary_dim // 2
    axis_map = (torch.arange(half, dtype=torch.int32, device=device) % num_axes).to(torch.int32)
    if num_axes == 1:
        positions = torch.randint(0, 500, (tokens,), dtype=torch.int64, device=device)
    else:
        positions = torch.randint(0, 500, (3, tokens), dtype=torch.int64, device=device)
    cache_loc = torch.randperm(128, dtype=torch.int32, device=device)[:tokens]

    ks_cce = torch.zeros(128, head_dim, dtype=torch.bfloat16, device=device)
    rp_cce = torch.zeros(128, 3, dtype=torch.int64, device=device)
    ks_ref = ks_cce.clone()
    rp_ref = rp_cce.clone()

    q_cce = qsa_index_q_norm_rope_store(
        qk, positions, cos_sin, axis_map, weight, cache_loc, ks_cce, rp_cce,
        num_q_heads, rotary_dim, 1e-6, is_neox, q_heads_padded=q_heads_padded, impl="cce",
    )
    q_ref = qsa_index_q_norm_rope_store(
        qk, positions, cos_sin, axis_map, weight, cache_loc, ks_ref, rp_ref,
        num_q_heads, rotary_dim, 1e-6, is_neox, q_heads_padded=q_heads_padded, impl="torch_native",
    )

    assert torch.equal(ks_cce, ks_ref)
    assert torch.equal(rp_cce, rp_ref)
    if q_heads_padded > 0:
        torch.testing.assert_close(q_cce.float(), q_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_groups", [1, 4, 19])
@pytest.mark.parametrize("compress_ratio", [2, 4])
@pytest.mark.parametrize("head_dim,rotary_dim", [(128, 64), (128, 128)])
@pytest.mark.parametrize("is_neox", [True, False])
def test_qsa_index_k_compress_store_matches_reference(
    num_groups, compress_ratio, head_dim, rotary_dim, is_neox
):
    torch.manual_seed(123)
    device = "npu"
    slots = 256
    ks = torch.randn(slots, head_dim, dtype=torch.bfloat16, device=device)
    group_locs = torch.randint(0, slots, (num_groups, compress_ratio), dtype=torch.int32, device=device)
    rope_pos = torch.randint(0, 500, (slots, 3), dtype=torch.int64, device=device)
    cos_sin = torch.randn(512, rotary_dim, dtype=torch.float32, device=device)
    axis_map = (torch.arange(rotary_dim // 2, dtype=torch.int32, device=device) % 3).to(torch.int32)
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.1
    write_locs = torch.randperm(64, dtype=torch.int32, device=device)[:num_groups]

    comp_cce = torch.zeros(64, head_dim, dtype=torch.bfloat16, device=device)
    comp_ref = comp_cce.clone()

    qsa_index_k_compress_store(
        ks, group_locs, rope_pos, cos_sin, axis_map, weight, write_locs, comp_cce,
        compress_ratio, rotary_dim, 1e-6, is_neox, impl="cce",
    )
    qsa_index_k_compress_store(
        ks, group_locs, rope_pos, cos_sin, axis_map, weight, write_locs, comp_ref,
        compress_ratio, rotary_dim, 1e-6, is_neox, impl="torch_native",
    )

    torch.testing.assert_close(comp_cce.float(), comp_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("rows", [1, 4, 8, 17])
@pytest.mark.parametrize("seq_len_mode", ["dense_short", "sparse_long", "mixed"])
@pytest.mark.parametrize("use_req_pool", [False, True])
def test_qsa_logical_to_physical_fused_blocks_exact(rows, seq_len_mode, use_req_pool):
    torch.manual_seed(77)
    device = "npu"
    ratio = 4
    block_topk = 512
    token_topk = block_topk * ratio
    max_len = 4096

    table = torch.randint(10, 100000, (32, max_len), dtype=torch.int32, device=device)
    t2b = torch.arange(rows, dtype=torch.int32, device=device)
    req_pool = torch.randperm(32, dtype=torch.int32, device=device)[:rows] if use_req_pool else None

    seq_lens = []
    qpos = []
    blocks = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        if seq_len_mode == "dense_short" or (seq_len_mode == "mixed" and r % 2 == 0):
            sl = 37 + r * 41
            nb = sl // ratio
            blocks[r, :nb] = torch.arange(nb, dtype=torch.int32, device=device)
        else:
            sl = 2500 + r * 53
            nb = sl // ratio
            blocks[r] = torch.randperm(nb, dtype=torch.int32, device=device)[:block_topk]
        seq_lens.append(sl)
        qpos.append(sl - 1)

    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    qpos_t = torch.tensor(qpos, dtype=torch.int32, device=device)

    out_cce = qsa_logical_to_physical(
        blocks, t2b, seq_lens_t, table,
        row_req_pool_indices=req_pool,
        query_positions=qpos_t,
        dense_prefix_limit=token_topk,
        block_compress_ratio=ratio,
        impl="cce",
    )
    out_ref = qsa_logical_to_physical(
        blocks, t2b, seq_lens_t, table,
        row_req_pool_indices=req_pool,
        query_positions=qpos_t,
        dense_prefix_limit=token_topk,
        block_compress_ratio=ratio,
        impl="torch_native",
    )
    assert out_cce.shape == (rows, token_topk + ratio - 1)
    assert torch.equal(out_cce, out_ref)


def test_qsa_logical_to_physical_ratio1_exact():
    torch.manual_seed(99)
    device = "npu"
    rows, cols = 8, 2051
    table = torch.randint(1, 50000, (16, 4096), dtype=torch.int32, device=device)
    t2b = torch.arange(rows, dtype=torch.int32, device=device)
    req_pool = torch.randperm(16, dtype=torch.int32, device=device)[:rows]
    seq_lens = torch.tensor([100, 500, 2051, 3000, 1, 2048, 2049, 4000], dtype=torch.int32, device=device)
    logical = torch.randint(-5, 4096, (rows, cols), dtype=torch.int32, device=device)

    out_cce = qsa_logical_to_physical(
        logical, t2b, seq_lens, table, row_req_pool_indices=req_pool, impl="cce"
    )
    out_ref = qsa_logical_to_physical(
        logical, t2b, seq_lens, table, row_req_pool_indices=req_pool, impl="torch_native"
    )
    assert torch.equal(out_cce, out_ref)
