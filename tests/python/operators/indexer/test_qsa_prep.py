"""Unit tests for fused QSA indexer prep and logical-to-physical slot mapping."""

import pytest
import torch
from sgl_kernel_npu.operators.indexer import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_logical_to_physical,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These operators target arch22 and arch35",
)


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 17, 32, 65])
@pytest.mark.parametrize(
    "head_dim,rotary_dim", [(128, 64), (128, 128), (64, 64), (96, 48)]
)
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("num_axes", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cos_sin_dtype", [torch.float32, torch.bfloat16])
def test_qsa_index_q_and_k_prep(
    num_tokens, head_dim, rotary_dim, is_neox, num_axes, dtype, cos_sin_dtype
):
    if cos_sin_dtype == torch.bfloat16 and (
        num_tokens not in (1, 32) or head_dim != 128
    ):
        pytest.skip("cover bf16 cos_sin_cache on representative shapes")
    torch.manual_seed(0)
    device = "npu"
    num_q_heads = 4
    slots = 256
    qk = (
        torch.randn(
            (num_tokens, (num_q_heads + 1) * head_dim), device=device, dtype=dtype
        )
        if num_tokens > 0
        else torch.empty((0, (num_q_heads + 1) * head_dim), device=device, dtype=dtype)
    )
    if num_axes == 1:
        positions = (
            torch.randint(0, 1024, (num_tokens,), device=device, dtype=torch.int64)
            if num_tokens > 0
            else torch.empty((0,), device=device, dtype=torch.int64)
        )
    else:
        positions = (
            torch.randint(0, 1024, (3, num_tokens), device=device, dtype=torch.int64)
            if num_tokens > 0
            else torch.empty((3, 0), device=device, dtype=torch.int64)
        )
    cos_sin = torch.randn((2048, rotary_dim), device=device, dtype=cos_sin_dtype)
    axis_map = torch.randint(0, 3, (rotary_dim // 2,), device=device, dtype=torch.int32)
    weight = torch.randn((head_dim,), device=device, dtype=dtype)
    cache_loc = (
        torch.randperm(slots, device=device, dtype=torch.int32)[:num_tokens]
        if num_tokens > 0
        else torch.empty((0,), device=device, dtype=torch.int32)
    )
    kb_ref = torch.zeros((slots, head_dim), device=device, dtype=dtype)
    kb_tri = kb_ref.clone()
    rb_ref = torch.zeros((slots, 3), device=device, dtype=torch.int64)
    rb_tri = rb_ref.clone()

    q_ref = qsa_index_q_norm_rope_store(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        kb_ref,
        rb_ref,
        num_q_heads,
        rotary_dim,
        1e-6,
        is_neox,
        impl="torch_native",
    )
    q_tri = qsa_index_q_norm_rope_store(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        kb_tri,
        rb_tri,
        num_q_heads,
        rotary_dim,
        1e-6,
        is_neox,
        impl="triton",
    )
    assert q_ref.shape == q_tri.shape
    if num_tokens > 0:
        tol = 5e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(q_tri, q_ref, rtol=tol, atol=tol)
        assert torch.equal(kb_tri, kb_ref)
        assert torch.equal(rb_tri, rb_ref)

    ng = num_tokens // 4
    glocs = (
        torch.randint(0, slots, (ng, 4), device=device, dtype=torch.int32)
        if ng > 0
        else torch.empty((0, 4), device=device, dtype=torch.int32)
    )
    wlocs = (
        torch.randperm(slots, device=device, dtype=torch.int32)[:ng]
        if ng > 0
        else torch.empty((0,), device=device, dtype=torch.int32)
    )
    cb_ref = torch.zeros((slots, head_dim), device=device, dtype=dtype)
    cb_tri = cb_ref.clone()
    qsa_index_k_compress_store(
        kb_ref,
        glocs,
        rb_ref,
        cos_sin,
        axis_map,
        weight,
        wlocs,
        cb_ref,
        4,
        rotary_dim,
        1e-6,
        is_neox,
        impl="torch_native",
    )
    qsa_index_k_compress_store(
        kb_tri,
        glocs,
        rb_tri,
        cos_sin,
        axis_map,
        weight,
        wlocs,
        cb_tri,
        4,
        rotary_dim,
        1e-6,
        is_neox,
        impl="triton",
    )
    if ng > 0:
        tol = 5e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(cb_tri, cb_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("rows", [0, 1, 4, 32, 128])
@pytest.mark.parametrize("cols", [0, 16, 2048, 2051])
@pytest.mark.parametrize("use_req_pool", [False, True])
def test_qsa_logical_to_physical(rows, cols, use_req_pool):
    torch.manual_seed(2)
    device = "npu"
    n_seqs = max(rows // 2, 1)
    table_rows = max(n_seqs * 2, 8)
    table_cols = 4096
    logical = (
        torch.randint(-5, 4200, (rows, cols), device=device, dtype=torch.int32)
        if (rows > 0 and cols > 0)
        else torch.empty((rows, cols), device=device, dtype=torch.int32)
    )
    seq_ids = (
        torch.randint(0, n_seqs, (rows,), device=device, dtype=torch.int32)
        if rows > 0
        else torch.empty((0,), device=device, dtype=torch.int32)
    )
    seq_lens = torch.randint(0, table_cols, (n_seqs,), device=device, dtype=torch.int32)
    table = torch.randint(
        0, 100000, (table_rows, table_cols), device=device, dtype=torch.int32
    )
    req_pool = (
        torch.randperm(table_rows, device=device, dtype=torch.int32)[:n_seqs]
        if use_req_pool
        else None
    )
    out_ref = qsa_logical_to_physical(
        logical, seq_ids, seq_lens, table, req_pool, impl="torch_native"
    )
    out_tri = qsa_logical_to_physical(
        logical, seq_ids, seq_lens, table, req_pool, impl="triton"
    )
    assert out_tri.shape == out_ref.shape and out_tri.dtype == torch.int32
    if rows > 0 and cols > 0:
        assert torch.equal(out_tri, out_ref)


@pytest.mark.parametrize("num_tokens", [0, 1, 16, 65])
@pytest.mark.parametrize("num_axes", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qsa_index_k_only_store(num_tokens, num_axes, dtype):
    """Test num_q_heads=0 fused raw-K + 3-axis RoPE pending-ring store (skip_scoring path)."""
    torch.manual_seed(7)
    device = "npu"
    head_dim, rotary_dim = 128, 64
    slots = 256
    k_only = (
        torch.randn((num_tokens, head_dim), device=device, dtype=dtype)
        if num_tokens > 0
        else torch.empty((0, head_dim), device=device, dtype=dtype)
    )
    if num_axes == 1:
        positions = (
            torch.randint(0, 1024, (num_tokens,), device=device, dtype=torch.int64)
            if num_tokens > 0
            else torch.empty((0,), device=device, dtype=torch.int64)
        )
    else:
        positions = (
            torch.randint(0, 1024, (3, num_tokens), device=device, dtype=torch.int64)
            if num_tokens > 0
            else torch.empty((3, 0), device=device, dtype=torch.int64)
        )
    cos_sin = torch.randn((2048, rotary_dim), device=device, dtype=torch.float32)
    axis_map = torch.zeros((rotary_dim // 2,), device=device, dtype=torch.int32)
    weight = torch.ones((head_dim,), device=device, dtype=dtype)
    cache_loc = (
        torch.randperm(slots, device=device, dtype=torch.int32)[:num_tokens]
        if num_tokens > 0
        else torch.empty((0,), device=device, dtype=torch.int32)
    )
    kb_ref = torch.zeros((slots, head_dim), device=device, dtype=dtype)
    kb_tri = kb_ref.clone()
    rb_ref = torch.zeros((slots, 3), device=device, dtype=torch.int64)
    rb_tri = rb_ref.clone()

    q_ref = qsa_index_q_norm_rope_store(
        k_only,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        kb_ref,
        rb_ref,
        0,
        rotary_dim,
        1e-6,
        True,
        q_heads_padded=0,
        impl="torch_native",
    )
    q_tri = qsa_index_q_norm_rope_store(
        k_only,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        kb_tri,
        rb_tri,
        0,
        rotary_dim,
        1e-6,
        True,
        q_heads_padded=0,
        impl="triton",
    )
    assert q_ref.shape == (num_tokens, 0, head_dim)
    assert q_tri.shape == (num_tokens, 0, head_dim)
    assert torch.equal(kb_tri, kb_ref)
    assert torch.equal(rb_tri, rb_ref)
