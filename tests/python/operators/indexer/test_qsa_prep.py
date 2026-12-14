"""Unit tests for fused QSA indexer prep and logical-to-physical slot mapping.

Core shapes run by default with shared accuracy/performance helpers; exhaustive
shape/layout sweeps run under ``-m extra_checks``.
"""

import pytest
import torch
from sgl_kernel_npu.operators.indexer import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_logical_to_physical,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_skip_acc_check
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These operators target arch22 and arch35",
)

QSA_PREP_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=5e-2),
    "torch.float16": AccuracyStandard(atol=5e-3, rtol=5e-3),
}
EXACT_K_STORE_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0, rtol=0),
    "torch.float16": AccuracyStandard(atol=0, rtol=0),
}

Q_PREP_PERF_SHAPES = {
    (1, 128, 64, True, 1, torch.bfloat16, torch.float32),
    (32, 128, 64, True, 3, torch.bfloat16, torch.float32),
}
K_COMPRESS_PERF_SHAPES = {
    (32, 128, 64, True, torch.bfloat16, torch.float32),
}
L2P_PERF_SHAPES = {
    (32, 2048, False),
    (128, 2051, True),
}


def _make_q_prep_inputs(
    num_tokens,
    head_dim,
    rotary_dim,
    num_axes,
    dtype,
    cos_sin_dtype,
    *,
    num_q_heads=4,
    slots=256,
    cos_sin_cols=None,
    rope_dtype=torch.int64,
    seed=0,
):
    torch.manual_seed(seed)
    qk = (
        torch.randn((num_tokens, (num_q_heads + 1) * head_dim), dtype=dtype)
        if num_tokens > 0
        else torch.empty((0, (num_q_heads + 1) * head_dim), dtype=dtype)
    )
    if num_axes == 1:
        positions = (
            torch.randint(0, 1024, (num_tokens,), dtype=torch.int64)
            if num_tokens > 0
            else torch.empty((0,), dtype=torch.int64)
        )
    else:
        positions = (
            torch.randint(0, 1024, (3, num_tokens), dtype=torch.int64)
            if num_tokens > 0
            else torch.empty((3, 0), dtype=torch.int64)
        )
    cs_width = rotary_dim if cos_sin_cols is None else cos_sin_cols
    cos_sin = torch.randn((2048, cs_width), dtype=cos_sin_dtype)
    axis_map = torch.randint(0, 3, (rotary_dim // 2,), dtype=torch.int32)
    weight = torch.randn((head_dim,), dtype=dtype)
    cache_loc = (
        torch.randperm(slots, dtype=torch.int32)[:num_tokens]
        if num_tokens > 0
        else torch.empty((0,), dtype=torch.int32)
    )
    # Initialize buffers with non-zero finite/in-bounds sentinels so untouched
    # slots are verified against accidental overwrites or zeroing.
    key_buf = torch.randn((slots, head_dim), dtype=dtype)
    rope_buf = torch.randint(1024, 2048, (slots, 3), dtype=rope_dtype)
    return qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf


def _assert_exact_k_and_rope_store(
    qk,
    positions,
    cache_loc,
    key_buf,
    rope_buf,
    initial_key_buf,
    initial_rope_buf,
    *,
    num_q_heads,
    head_dim,
):
    """Independently verify exact raw-K copy, RoPE positions, and untouched slots."""
    expected_key = initial_key_buf.clone()
    expected_rope = initial_rope_buf.clone()
    num_tokens = qk.shape[0]
    if num_tokens > 0:
        loc = cache_loc.long()
        k_raw = qk[:, num_q_heads * head_dim : (num_q_heads + 1) * head_dim]
        k_expected = k_raw.to(expected_key.dtype).contiguous()
        expected_key[loc] = k_expected
        if positions.ndim == 1:
            pos3 = positions.unsqueeze(1).expand(num_tokens, 3)
        elif positions.shape[0] == 1:
            pos3 = positions[0].unsqueeze(1).expand(num_tokens, 3)
        else:
            pos3 = positions[:3].transpose(0, 1)
        pos3_expected = pos3.to(expected_rope.dtype).contiguous()
        expected_rope[loc] = pos3_expected

        assert torch.equal(key_buf[loc], k_expected)
        assert torch.equal(rope_buf[loc], pos3_expected)

    assert torch.equal(key_buf, expected_key)
    assert torch.equal(rope_buf, expected_rope)

    untouched = torch.ones(key_buf.shape[0], dtype=torch.bool, device=key_buf.device)
    if num_tokens > 0:
        untouched[cache_loc.long()] = False
    assert torch.equal(key_buf[untouched], initial_key_buf[untouched])
    assert torch.equal(rope_buf[untouched], initial_rope_buf[untouched])


def _check_q_prep_accuracy(
    qk,
    positions,
    cos_sin,
    axis_map,
    weight,
    cache_loc,
    key_buf,
    rope_buf,
    *,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    standard=QSA_PREP_STANDARD,
):
    initial_key_buf = key_buf.clone()
    initial_rope_buf = rope_buf.clone()
    kwargs = {
        "key_state_buffer": key_buf,
        "rope_position_buffer": rope_buf,
        "num_q_heads": num_q_heads,
        "rotary_dim": rotary_dim,
        "eps": eps,
        "is_neox_style": is_neox_style,
    }
    if q_heads_padded is not None:
        kwargs["q_heads_padded"] = q_heads_padded
    executor = check_accuracy(
        qsa_index_q_norm_rope_store,
        args=(qk, positions, cos_sin, axis_map, weight, cache_loc),
        kwargs=kwargs,
        standard=standard,
        mutable_kwargs=("key_state_buffer", "rope_position_buffer"),
    )
    if not get_skip_acc_check():
        _assert_exact_k_and_rope_store(
            qk,
            positions,
            cache_loc,
            key_buf,
            rope_buf,
            initial_key_buf,
            initial_rope_buf,
            num_q_heads=num_q_heads,
            head_dim=weight.shape[0],
        )
    return executor


def _make_k_compress_inputs(
    num_groups,
    head_dim,
    rotary_dim,
    dtype,
    cos_sin_dtype,
    *,
    compress_ratio=4,
    slots=256,
    cos_sin_cols=None,
    seed=1,
):
    torch.manual_seed(seed)
    key_buf = torch.randn((slots, head_dim), dtype=dtype)
    rope_buf = torch.randint(0, 1024, (slots, 3), dtype=torch.int64)
    cs_width = rotary_dim if cos_sin_cols is None else cos_sin_cols
    cos_sin = torch.randn((2048, cs_width), dtype=cos_sin_dtype)
    axis_map = torch.randint(0, 3, (rotary_dim // 2,), dtype=torch.int32)
    weight = torch.randn((head_dim,), dtype=dtype)
    group_locs = (
        torch.randint(0, slots, (num_groups, compress_ratio), dtype=torch.int32)
        if num_groups > 0
        else torch.empty((0, compress_ratio), dtype=torch.int32)
    )
    write_locs = (
        torch.randperm(slots, dtype=torch.int32)[:num_groups]
        if num_groups > 0
        else torch.empty((0,), dtype=torch.int32)
    )
    comp_buf = torch.zeros((slots, head_dim), dtype=dtype)
    return (
        key_buf,
        group_locs,
        rope_buf,
        cos_sin,
        axis_map,
        weight,
        write_locs,
        comp_buf,
    )


def _make_l2p_inputs(rows, cols, use_req_pool, *, seed=2):
    torch.manual_seed(seed)
    n_seqs = max(rows // 2, 1)
    table_rows = max(n_seqs * 2, 8)
    table_cols = 4096
    logical = (
        torch.randint(-5, 4200, (rows, cols), dtype=torch.int32)
        if (rows > 0 and cols > 0)
        else torch.empty((rows, cols), dtype=torch.int32)
    )
    seq_ids = (
        torch.randint(0, n_seqs, (rows,), dtype=torch.int32)
        if rows > 0
        else torch.empty((0,), dtype=torch.int32)
    )
    seq_lens = torch.randint(0, table_cols, (n_seqs,), dtype=torch.int32)
    table = torch.randint(0, 100000, (table_rows, table_cols), dtype=torch.int32)
    req_pool = (
        torch.randperm(table_rows, dtype=torch.int32)[:n_seqs] if use_req_pool else None
    )
    return logical, seq_ids, seq_lens, table, req_pool


@pytest.mark.parametrize(
    "num_tokens,head_dim,rotary_dim,is_neox,num_axes,dtype,cos_sin_dtype",
    [
        pytest.param(
            1,
            128,
            64,
            True,
            1,
            torch.bfloat16,
            torch.float32,
            id="qsa-decode-b1-d128-r64-neox-1d-bf16",
        ),
        pytest.param(
            32,
            128,
            64,
            True,
            3,
            torch.bfloat16,
            torch.float32,
            id="qsa-verify-t32-d128-r64-neox-3d-bf16",
        ),
        pytest.param(
            65,
            128,
            128,
            False,
            3,
            torch.bfloat16,
            torch.bfloat16,
            id="qsa-prefill-t65-d128-r128-interleave-3d-bf16-cossin-bf16",
        ),
        pytest.param(
            17,
            96,
            48,
            False,
            1,
            torch.float16,
            torch.float32,
            id="edge-nonpow2-t17-d96-r48-interleave-fp16",
        ),
        pytest.param(
            4,
            64,
            64,
            True,
            1,
            torch.float16,
            torch.float32,
            id="edge-t4-d64-r64-neox-fp16",
        ),
        pytest.param(
            0,
            128,
            64,
            True,
            1,
            torch.bfloat16,
            torch.float32,
            id="edge-empty-t0-bf16",
        ),
    ],
)
def test_qsa_index_q_norm_rope_store(
    num_tokens, head_dim, rotary_dim, is_neox, num_axes, dtype, cos_sin_dtype
):
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf = (
        _make_q_prep_inputs(
            num_tokens, head_dim, rotary_dim, num_axes, dtype, cos_sin_dtype
        )
    )
    executor = _check_q_prep_accuracy(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        key_buf,
        rope_buf,
        num_q_heads=4,
        rotary_dim=rotary_dim,
        eps=1e-6,
        is_neox_style=is_neox,
    )
    check_performance(
        executor,
        enable_perf=(
            num_tokens,
            head_dim,
            rotary_dim,
            is_neox,
            num_axes,
            dtype,
            cos_sin_dtype,
        )
        in Q_PREP_PERF_SHAPES,
    )


def test_qsa_index_q_norm_rope_store_padded_heads():
    """q_heads_padded > num_q_heads must zero-pad trailing Q heads."""
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf = (
        _make_q_prep_inputs(8, 128, 64, 3, torch.bfloat16, torch.float32, seed=5)
    )
    executor = _check_q_prep_accuracy(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        key_buf,
        rope_buf,
        num_q_heads=4,
        rotary_dim=64,
        eps=1e-6,
        is_neox_style=True,
        q_heads_padded=8,
    )
    out = executor()
    assert out.shape == (8, 8, 128)
    assert (out[:, 4:, :] == 0).all()


@pytest.mark.parametrize(
    "num_groups,head_dim,rotary_dim,is_neox,dtype,cos_sin_dtype",
    [
        pytest.param(
            1,
            128,
            64,
            True,
            torch.bfloat16,
            torch.float32,
            id="qsa-decode-g1-d128-r64-neox-bf16",
        ),
        pytest.param(
            32,
            128,
            64,
            True,
            torch.bfloat16,
            torch.float32,
            id="qsa-prefill-g32-d128-r64-neox-bf16",
        ),
        pytest.param(
            16,
            128,
            128,
            False,
            torch.bfloat16,
            torch.bfloat16,
            id="qsa-prefill-g16-d128-r128-interleave-bf16-cossin-bf16",
        ),
        pytest.param(
            4,
            96,
            48,
            False,
            torch.float16,
            torch.float32,
            id="edge-nonpow2-g4-d96-r48-interleave-fp16",
        ),
        pytest.param(
            0,
            128,
            64,
            True,
            torch.bfloat16,
            torch.float32,
            id="edge-empty-g0-bf16",
        ),
    ],
)
def test_qsa_index_k_compress_store(
    num_groups, head_dim, rotary_dim, is_neox, dtype, cos_sin_dtype
):
    key_buf, group_locs, rope_buf, cos_sin, axis_map, weight, write_locs, comp_buf = (
        _make_k_compress_inputs(num_groups, head_dim, rotary_dim, dtype, cos_sin_dtype)
    )
    executor = check_accuracy(
        qsa_index_k_compress_store,
        args=(key_buf, group_locs, rope_buf, cos_sin, axis_map, weight, write_locs),
        kwargs={
            "compressed_k_buffer": comp_buf,
            "compress_ratio": 4,
            "rotary_dim": rotary_dim,
            "eps": 1e-6,
            "is_neox_style": is_neox,
        },
        standard=QSA_PREP_STANDARD,
        mutable_kwargs=("compressed_k_buffer",),
    )
    check_performance(
        executor,
        enable_perf=(
            num_groups,
            head_dim,
            rotary_dim,
            is_neox,
            dtype,
            cos_sin_dtype,
        )
        in K_COMPRESS_PERF_SHAPES,
    )


@pytest.mark.parametrize(
    "rows,cols,use_req_pool",
    [
        pytest.param(32, 2048, False, id="qsa-verify-r32-c2048-eager"),
        pytest.param(128, 2051, True, id="qsa-prefill-r128-c2051-reqpool"),
        pytest.param(1, 2048, True, id="qsa-decode-r1-c2048-reqpool"),
        pytest.param(4, 16, False, id="edge-small-r4-c16-eager"),
        pytest.param(0, 2048, False, id="edge-empty-rows"),
        pytest.param(4, 0, True, id="edge-empty-cols"),
    ],
)
def test_qsa_logical_to_physical(rows, cols, use_req_pool):
    logical, seq_ids, seq_lens, table, req_pool = _make_l2p_inputs(
        rows, cols, use_req_pool
    )
    executor = check_accuracy(
        qsa_logical_to_physical,
        args=(logical, seq_ids, seq_lens, table, req_pool),
    )
    check_performance(
        executor, enable_perf=(rows, cols, use_req_pool) in L2P_PERF_SHAPES
    )


@pytest.mark.parametrize(
    "num_tokens,num_axes,dtype",
    [
        pytest.param(0, 1, torch.bfloat16, id="empty-1d-bf16"),
        pytest.param(1, 1, torch.bfloat16, id="single-1d-bf16"),
        pytest.param(16, 3, torch.bfloat16, id="batch-t16-3d-bf16"),
        pytest.param(65, 3, torch.float16, id="tail-t65-3d-fp16"),
    ],
)
def test_qsa_index_k_only_store(num_tokens, num_axes, dtype):
    """Test num_q_heads=0 fused raw-K + 3-axis RoPE pending-ring store (skip_scoring path)."""
    k_only, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf = (
        _make_q_prep_inputs(
            num_tokens,
            128,
            64,
            num_axes,
            dtype,
            torch.float32,
            num_q_heads=0,
            seed=7,
        )
    )
    executor = _check_q_prep_accuracy(
        k_only,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        key_buf,
        rope_buf,
        num_q_heads=0,
        rotary_dim=64,
        eps=1e-6,
        is_neox_style=True,
        q_heads_padded=0,
        standard=EXACT_K_STORE_STANDARD,
    )
    assert executor().shape == (num_tokens, 0, 128)


@pytest.mark.parametrize("num_q_heads", [0, 4], ids=["k-only", "qk-full"])
@pytest.mark.parametrize("num_axes", [1, 3], ids=["1d", "3d"])
def test_qsa_index_store_int32_rope_buffer(num_q_heads, num_axes):
    """Verify exact raw-K and int32 rope_position_buffer writes for Q+K and K-only paths."""
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf = (
        _make_q_prep_inputs(
            17,
            128,
            64,
            num_axes,
            torch.bfloat16,
            torch.float32,
            num_q_heads=num_q_heads,
            rope_dtype=torch.int32,
            seed=9,
        )
    )
    _check_q_prep_accuracy(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        key_buf,
        rope_buf,
        num_q_heads=num_q_heads,
        rotary_dim=64,
        eps=1e-6,
        is_neox_style=True,
        q_heads_padded=0 if num_q_heads == 0 else None,
        standard=EXACT_K_STORE_STANDARD if num_q_heads == 0 else QSA_PREP_STANDARD,
    )


def test_qsa_index_prep_wide_cos_sin_cache():
    """cos_sin_cache wider than rotary_dim must index rows using stride(0)."""
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf = (
        _make_q_prep_inputs(
            8,
            128,
            64,
            3,
            torch.bfloat16,
            torch.float32,
            slots=32,
            cos_sin_cols=96,
            seed=11,
        )
    )
    _check_q_prep_accuracy(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        key_buf,
        rope_buf,
        num_q_heads=4,
        rotary_dim=64,
        eps=1e-6,
        is_neox_style=True,
    )

    group_locs = torch.arange(8, dtype=torch.int32).view(2, 4)
    write_locs = torch.tensor([0, 1], dtype=torch.int32)
    comp_buf = torch.zeros((8, 128), dtype=torch.bfloat16)
    check_accuracy(
        qsa_index_k_compress_store,
        args=(key_buf, group_locs, rope_buf, cos_sin, axis_map, weight, write_locs),
        kwargs={
            "compressed_k_buffer": comp_buf,
            "compress_ratio": 4,
            "rotary_dim": 64,
            "eps": 1e-6,
            "is_neox_style": True,
        },
        standard=QSA_PREP_STANDARD,
        mutable_kwargs=("compressed_k_buffer",),
    )


@pytest.mark.parametrize(
    "dense_prefix_limit",
    [
        pytest.param(0, id="zero-dense-prefix"),
        pytest.param(64, id="mixed-dense-and-sparse"),
    ],
)
def test_qsa_logical_to_physical_block_compress(dense_prefix_limit):
    """block_compress_ratio > 1 must match multiset of slots with zero or positive dense prefix."""
    torch.manual_seed(13)
    rows, in_cols, ratio = 4, 16, 4
    table_rows, table_cols = 8, 128
    seq_ids = torch.arange(rows, dtype=torch.int32)
    seq_lens = torch.tensor([43, 64, 95, 110], dtype=torch.int32)
    query_positions = seq_lens - 1
    logical = torch.full((rows, in_cols), -1, dtype=torch.int32)
    for r in range(rows):
        n_complete = int(seq_lens[r].item()) // ratio
        if n_complete <= in_cols:
            # Short rows select the full prefix 0..n_complete-1 (matching qsa_topk).
            logical[r, :n_complete] = torch.arange(n_complete, dtype=torch.int32)
        else:
            k_valid = in_cols if r == 2 else in_cols - 2
            logical[r, :k_valid] = torch.randperm(n_complete, dtype=torch.int32)[
                :k_valid
            ]
    table = torch.randint(0, 10000, (table_rows, table_cols), dtype=torch.int32)
    check_accuracy(
        qsa_logical_to_physical,
        args=(logical, seq_ids, seq_lens, table),
        kwargs={
            "query_positions": query_positions,
            "dense_prefix_limit": dense_prefix_limit,
            "block_compress_ratio": ratio,
        },
        result_transform=lambda x: x.sort(dim=-1).values,
    )


@pytest.mark.parametrize("num_q_heads", [0, 4], ids=["k-only", "qk-full"])
def test_qsa_index_q_norm_rope_store_rejects_invalid_buffers(num_q_heads):
    """Reject narrow/mismatched buffer widths, mismatched slot counts, and bad layouts."""
    head_dim, rotary_dim, slots = 128, 64, 16
    qk, positions, cos_sin, axis_map, weight, cache_loc, kb_good, rb_good = (
        _make_q_prep_inputs(
            4,
            head_dim,
            rotary_dim,
            1,
            torch.bfloat16,
            torch.float32,
            num_q_heads=num_q_heads,
            slots=slots,
            seed=21,
        )
    )
    wide_pool = torch.zeros((slots, head_dim + 32), dtype=torch.bfloat16)

    # Valid row-strided slice with exact head_dim width and stride(1) == 1 must work.
    valid_kb_view = wide_pool[:, :head_dim]
    qsa_index_q_norm_rope_store(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        valid_kb_view,
        rb_good.clone(),
        num_q_heads,
        rotary_dim,
        1e-6,
        True,
        impl="triton",
    )

    for impl in ("triton", "torch_native"):
        for bad_kb in (
            wide_pool[:, : head_dim - 16],
            torch.zeros((slots, head_dim - 16), dtype=torch.bfloat16),
            torch.zeros((slots, head_dim + 16), dtype=torch.bfloat16),
        ):
            with pytest.raises(ValueError, match="key_state_buffer"):
                qsa_index_q_norm_rope_store(
                    qk,
                    positions,
                    cos_sin,
                    axis_map,
                    weight,
                    cache_loc,
                    bad_kb,
                    rb_good,
                    num_q_heads,
                    rotary_dim,
                    1e-6,
                    True,
                    impl=impl,
                )
        for bad_rb in (
            torch.zeros((slots - 4, 3), dtype=torch.int64),
            torch.zeros((slots + 4, 3), dtype=torch.int64),
            torch.zeros((slots, 2), dtype=torch.int64),
        ):
            with pytest.raises(ValueError, match="rope_position_buffer"):
                qsa_index_q_norm_rope_store(
                    qk,
                    positions,
                    cos_sin,
                    axis_map,
                    weight,
                    cache_loc,
                    kb_good,
                    bad_rb,
                    num_q_heads,
                    rotary_dim,
                    1e-6,
                    True,
                    impl=impl,
                )

    kb_noncontig = torch.zeros((head_dim, slots), dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="key_state_buffer"):
        qsa_index_q_norm_rope_store(
            qk,
            positions,
            cos_sin,
            axis_map,
            weight,
            cache_loc,
            kb_noncontig,
            rb_good,
            num_q_heads,
            rotary_dim,
            1e-6,
            True,
            impl="triton",
        )

    rb_noncontig = torch.zeros((3, slots), dtype=torch.int64).t()
    with pytest.raises(ValueError, match="rope_position_buffer"):
        qsa_index_q_norm_rope_store(
            qk,
            positions,
            cos_sin,
            axis_map,
            weight,
            cache_loc,
            kb_good,
            rb_noncontig,
            num_q_heads,
            rotary_dim,
            1e-6,
            True,
            impl="triton",
        )

    if num_q_heads > 0:
        with pytest.raises(ValueError, match="out_dtype"):
            qsa_index_q_norm_rope_store(
                qk,
                positions,
                cos_sin,
                axis_map,
                weight,
                cache_loc,
                kb_good,
                rb_good,
                num_q_heads,
                rotary_dim,
                1e-6,
                True,
                out_dtype=torch.float16,
                impl="triton",
            )


def test_qsa_index_k_compress_store_rejects_invalid_buffers():
    """Reject narrow/mismatched K cache widths, slot-count mismatches, and bad layouts."""
    head_dim, rotary_dim, slots = 128, 64, 16
    kb_good, group_locs, rb_good, cos_sin, axis_map, weight, write_locs, cb_good = (
        _make_k_compress_inputs(
            2, head_dim, rotary_dim, torch.bfloat16, torch.float32, slots=slots, seed=23
        )
    )
    wide_pool = torch.zeros((slots, head_dim + 32), dtype=torch.bfloat16)

    # Valid row-strided slice with exact head_dim width and stride(1) == 1 must work.
    valid_cb_view = wide_pool[:, :head_dim]
    qsa_index_k_compress_store(
        kb_good,
        group_locs,
        rb_good,
        cos_sin,
        axis_map,
        weight,
        write_locs,
        valid_cb_view,
        4,
        rotary_dim,
        1e-6,
        True,
        impl="triton",
    )

    for impl in ("triton", "torch_native"):
        for bad_kb in (
            wide_pool[:, : head_dim - 16],
            torch.zeros((slots, head_dim - 16), dtype=torch.bfloat16),
            torch.zeros((slots, head_dim + 16), dtype=torch.bfloat16),
        ):
            with pytest.raises(ValueError, match="key_state_buffer"):
                qsa_index_k_compress_store(
                    bad_kb,
                    group_locs,
                    rb_good,
                    cos_sin,
                    axis_map,
                    weight,
                    write_locs,
                    cb_good,
                    4,
                    rotary_dim,
                    1e-6,
                    True,
                    impl=impl,
                )
        for bad_cb in (
            wide_pool[:, : head_dim - 16],
            torch.zeros((slots, head_dim - 16), dtype=torch.bfloat16),
            torch.zeros((slots, head_dim + 16), dtype=torch.bfloat16),
        ):
            with pytest.raises(ValueError, match="compressed_k_buffer"):
                qsa_index_k_compress_store(
                    kb_good,
                    group_locs,
                    rb_good,
                    cos_sin,
                    axis_map,
                    weight,
                    write_locs,
                    bad_cb,
                    4,
                    rotary_dim,
                    1e-6,
                    True,
                    impl=impl,
                )
        for bad_rb in (
            torch.zeros((slots - 4, 3), dtype=torch.int64),
            torch.zeros((slots + 4, 3), dtype=torch.int64),
            torch.zeros((slots, 2), dtype=torch.int64),
        ):
            with pytest.raises(ValueError, match="rope_position_buffer"):
                qsa_index_k_compress_store(
                    kb_good,
                    group_locs,
                    bad_rb,
                    cos_sin,
                    axis_map,
                    weight,
                    write_locs,
                    cb_good,
                    4,
                    rotary_dim,
                    1e-6,
                    True,
                    impl=impl,
                )

    kb_noncontig = torch.zeros((head_dim, slots), dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="key_state_buffer"):
        qsa_index_k_compress_store(
            kb_noncontig,
            group_locs,
            rb_good,
            cos_sin,
            axis_map,
            weight,
            write_locs,
            cb_good,
            4,
            rotary_dim,
            1e-6,
            True,
            impl="triton",
        )

    cb_noncontig = torch.zeros((head_dim, slots), dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="compressed_k_buffer"):
        qsa_index_k_compress_store(
            kb_good,
            group_locs,
            rb_good,
            cos_sin,
            axis_map,
            weight,
            write_locs,
            cb_noncontig,
            4,
            rotary_dim,
            1e-6,
            True,
            impl="triton",
        )


@pytest.mark.extra_checks
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 17, 32, 65], ids=lambda n: f"t{n}")
@pytest.mark.parametrize(
    "head_dim,rotary_dim",
    [(128, 64), (128, 128), (64, 64), (96, 48)],
    ids=["d128-r64", "d128-r128", "d64-r64", "d96-r48"],
)
@pytest.mark.parametrize("is_neox", [True, False], ids=["neox", "interleave"])
@pytest.mark.parametrize("num_axes", [1, 3], ids=["1d", "3d"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "cos_sin_dtype", [torch.float32, torch.bfloat16], ids=["cs-fp32", "cs-bf16"]
)
def test_qsa_index_q_and_k_prep_sweep(
    num_tokens, head_dim, rotary_dim, is_neox, num_axes, dtype, cos_sin_dtype
):
    if cos_sin_dtype == torch.bfloat16 and (
        num_tokens not in (1, 32) or head_dim != 128
    ):
        pytest.skip("cover bf16 cos_sin_cache on representative shapes")
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf = (
        _make_q_prep_inputs(
            num_tokens, head_dim, rotary_dim, num_axes, dtype, cos_sin_dtype
        )
    )
    _check_q_prep_accuracy(
        qk,
        positions,
        cos_sin,
        axis_map,
        weight,
        cache_loc,
        key_buf,
        rope_buf,
        num_q_heads=4,
        rotary_dim=rotary_dim,
        eps=1e-6,
        is_neox_style=is_neox,
    )

    ng = num_tokens // 4
    slots = key_buf.shape[0]
    glocs = (
        torch.randint(0, slots, (ng, 4), dtype=torch.int32)
        if ng > 0
        else torch.empty((0, 4), dtype=torch.int32)
    )
    wlocs = (
        torch.randperm(slots, dtype=torch.int32)[:ng]
        if ng > 0
        else torch.empty((0,), dtype=torch.int32)
    )
    comp_buf = torch.zeros((slots, head_dim), dtype=dtype)
    check_accuracy(
        qsa_index_k_compress_store,
        args=(key_buf, glocs, rope_buf, cos_sin, axis_map, weight, wlocs),
        kwargs={
            "compressed_k_buffer": comp_buf,
            "compress_ratio": 4,
            "rotary_dim": rotary_dim,
            "eps": 1e-6,
            "is_neox_style": is_neox,
        },
        standard=QSA_PREP_STANDARD,
        mutable_kwargs=("compressed_k_buffer",),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("rows", [0, 1, 4, 32, 128], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("cols", [0, 16, 2048, 2051], ids=lambda c: f"c{c}")
@pytest.mark.parametrize("use_req_pool", [False, True], ids=["eager", "reqpool"])
def test_qsa_logical_to_physical_sweep(rows, cols, use_req_pool):
    logical, seq_ids, seq_lens, table, req_pool = _make_l2p_inputs(
        rows, cols, use_req_pool
    )
    check_accuracy(
        qsa_logical_to_physical,
        args=(logical, seq_ids, seq_lens, table, req_pool),
    )
