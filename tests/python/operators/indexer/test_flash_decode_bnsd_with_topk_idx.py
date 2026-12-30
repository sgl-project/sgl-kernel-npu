"""Accuracy/performance tests for indexer.flash_decode_bnsd_with_topk_idx.

``topk_idx`` is int32 and compared exactly, so ``build_inputs`` encodes the
block index in the scores. Run from the repo root with an NPU and
``torch_npu``/Triton-Ascend installed; see ``tests/python/README.md``.

The full attention path (``disable_index_value=False``) has no ``torch_native``
reference, so its cases compare against a float64 CPU reference written here.
"""

import importlib

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

BLOCK = 128
HEAD_DIM = 128


def build_inputs(
    *,
    batch=1,
    q_heads=1,
    kv_heads=1,
    seq_lens=(4096,),
    max_seqlen=None,
    topk=16,
    score_type="max",
    page="direct",
    packed=False,
    index_dtype=torch.int32,
    mode="spaced",
    fused=True,
):
    """Create one case's inputs; ``mode="desc"`` flips the block-score order.

    Scores are ``block_index + last_valid_token``, encoded in bf16-exact
    channels so adjacent blocks never tie, even at 1M context.
    """
    gqa = q_heads // kv_heads
    seq_lens = tuple(seq_lens)
    assert len(seq_lens) == (batch * gqa if packed else batch)
    capacity = max(1, max((length + BLOCK - 1) // BLOCK for length in seq_lens))
    if max_seqlen is None:
        max_seqlen = max(seq_lens)

    torch.manual_seed(42)
    q = torch.randn(batch, q_heads, HEAD_DIM, dtype=torch.bfloat16)
    k_cache = torch.zeros(capacity, BLOCK, kv_heads, HEAD_DIM, dtype=torch.bfloat16)
    index = torch.arange(capacity, dtype=torch.float32)
    if mode == "desc":
        index = index.flip(0)
    k_cache[:, :, :, 0] = (index % 256).view(-1, 1, 1)
    k_cache[:, :, :, 1] = (index // 256).view(-1, 1, 1)
    k_cache[:, :, :, 2] = torch.arange(BLOCK, dtype=torch.float32).view(1, -1, 1)
    q[:, :, 0] = 1.0
    q[:, :, 1] = 256.0
    q[:, :, 2] = 1.0

    block_table = req_to_token = req_pool_indices = None
    if page == "table":
        block_table = torch.arange(capacity, dtype=index_dtype).view(1, -1)
        block_table = block_table.repeat(batch, 1).contiguous()
    else:
        req_to_token = torch.zeros(batch, capacity * BLOCK, dtype=index_dtype)
        req_to_token[:, ::BLOCK] = torch.arange(capacity, dtype=index_dtype) * BLOCK
        req_pool_indices = torch.arange(batch, dtype=index_dtype)

    return dict(
        q=q,
        sink=None,
        k_cache_bnsd=k_cache,
        v_cache_bnsd=None,
        block_table=block_table,
        seq_lens=torch.tensor(seq_lens, dtype=index_dtype),
        max_seqlen=max_seqlen,
        block_size=BLOCK,
        topk=topk,
        init_blocks=0,
        local_blocks=0,
        score_type=score_type,
        disable_index_value=True,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        max_num_blocks=capacity,
        num_pages=capacity,
        packed_seq_lens=packed,
        runtime_fill_only=True,
        fused_append_local=fused,
    )


def run_case(*, perf=False, skip_acc=False, **params):
    from sgl_kernel_npu.operators.indexer import flash_decode_bnsd_with_topk_idx

    executor = check_accuracy(
        flash_decode_bnsd_with_topk_idx,
        kwargs=build_inputs(**params),
        skip_acc_check=skip_acc,
    )
    result = executor()[1]
    check_performance(executor, enable_perf=perf)
    return result


@pytest.mark.parametrize(
    ("batch", "q_heads", "seq_lens"),
    [
        pytest.param(1, 1, (131072,), id="minimax-m3-decode-1x128k"),
        pytest.param(16, 1, (4096,) * 16, id="minimax-m3-decode-16x4k"),
        pytest.param(4, 2, (32768,) * 4, id="minimax-m3-decode-4x32k-tp2"),
        pytest.param(4, 4, (8192,) * 4, id="minimax-m3-decode-4x8k-tp1"),
    ],
)
def test_decode(batch, q_heads, seq_lens):
    run_case(batch=batch, q_heads=q_heads, seq_lens=seq_lens, perf=True)


def test_graph_capture_capacity():
    run_case(seq_lens=(4096,), max_seqlen=1048576, perf=True)


def test_long_context_1m():
    run_case(seq_lens=(1048576,), perf=True, skip_acc=True)


@pytest.mark.parametrize(
    ("batch", "q_heads", "seq_lens"),
    [
        pytest.param(4, 3, tuple(range(4096, 4108)), id="minimax-m3-verify-packed-4x3"),
        pytest.param(12, 1, (4096,) * 12, id="minimax-m3-verify-packed-flat"),
    ],
)
def test_packed(batch, q_heads, seq_lens):
    run_case(
        batch=batch,
        q_heads=q_heads,
        seq_lens=seq_lens,
        max_seqlen=1048576,
        packed=True,
        perf=True,
    )


@pytest.mark.extra_checks
def test_block_table_int64():
    run_case(batch=2, seq_lens=(4096, 1024), page="table", index_dtype=torch.int64)


@pytest.mark.extra_checks
def test_lse():
    run_case(score_type="lse")


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"topk": 0}, id="edge-topk-zero"),
        pytest.param({"seq_lens": (0,), "max_seqlen": 128, "topk": 4}, id="edge-empty"),
        pytest.param({"seq_lens": (100,)}, id="edge-sl-lt-block"),
        pytest.param(
            {"seq_lens": (2048,), "topk": 20, "fused": False}, id="edge-topk-ge-blocks"
        ),
        pytest.param(
            {"batch": 2, "seq_lens": (129, 257), "topk": 1}, id="edge-unaligned"
        ),
    ],
)
def test_edges(params):
    run_case(**params)


@pytest.mark.extra_checks
def test_local_block_append_contract():
    assert run_case(seq_lens=(512,), topk=2)[0, 0].tolist() == [3, 2, -1]
    assert run_case(seq_lens=(512,), topk=2, mode="desc")[0, 0].tolist() == [0, 1, 3]


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param((256,), id="edge-two-pages-topk-exhaustion"),
        pytest.param(
            (128, 129),
            id="edge-packed-page-boundary",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_fused_short_row_padding(seq_lens):
    result = run_case(
        q_heads=len(seq_lens),
        seq_lens=seq_lens,
        topk=4,
        packed=len(seq_lens) > 1,
    )
    for row, length in zip(result[:, 0].tolist(), seq_lens):
        count = (length + BLOCK - 1) // BLOCK
        assert sorted(row[:count]) == list(range(count))
        assert row[count:] == [-1] * (5 - count)


def _base(**overrides):
    return build_inputs(seq_lens=(256,), topk=4, **overrides)


def _rejected(**kwargs):
    from sgl_kernel_npu.operators.indexer import flash_decode_bnsd_with_topk_idx

    with pytest.raises(AssertionError):
        flash_decode_bnsd_with_topk_idx(**kwargs)


@pytest.mark.extra_checks
def test_missing_page_source():
    _rejected(**{**_base(), "req_to_token": None, "req_pool_indices": None})


@pytest.mark.extra_checks
def test_invalid_direct_page_source():
    for field in ("max_num_blocks", "num_pages"):
        _rejected(**{**_base(), field: 0})


@pytest.mark.extra_checks
def test_packed_requires_single_kv_head():
    kwargs = build_inputs(
        batch=1, q_heads=4, kv_heads=2, seq_lens=(256, 256), packed=True
    )
    _rejected(**kwargs)


@pytest.mark.extra_checks
def test_torch_native_rejects_attention():
    _rejected(**{**_base(), "disable_index_value": False}, impl="torch_native")


# Attention over a few hundred bf16/fp16 tokens accumulates more error than the
# elementwise default.
_ATTENTION_STANDARD = {
    "torch.float16": AccuracyStandard(atol=2e-2, rtol=2e-2),
    "torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=5e-2),
}


def build_attention_inputs(
    *,
    seq_lens=(0, 580, 1024),
    q_heads=4,
    kv_heads=2,
    dtype=torch.bfloat16,
    with_sink=False,
    num_kv_chunks=4,
):
    """Create one case of the full attention path, one row per ``seq_lens`` entry.

    Every row owns a disjoint block range and an empty row points at a block of
    NaN/inf, the stale pages a padded slot can reference. Returns the keyword
    arguments of the operator; ``sm_scale`` stays at its default.
    """
    torch.manual_seed(42)
    seq_lens = tuple(seq_lens)
    blocks = [(length + BLOCK - 1) // BLOCK for length in seq_lens]
    cache = (1 + sum(blocks), BLOCK, kv_heads, HEAD_DIM)
    q = torch.randn(len(seq_lens), q_heads, HEAD_DIM, dtype=dtype)
    k_cache = torch.randn(cache, dtype=dtype)
    v_cache = torch.randn(cache, dtype=dtype)
    k_cache[0] = float("nan")
    v_cache[0] = float("inf")
    block_table = torch.zeros(len(seq_lens), max(1, max(blocks)), dtype=torch.int32)
    start = 1
    for row, count in enumerate(blocks):
        block_table[row, :count] = torch.arange(start, start + count, dtype=torch.int32)
        start += count
    sink = torch.randn(q_heads, HEAD_DIM, dtype=dtype) if with_sink else None
    return dict(
        q=q,
        sink=sink,
        k_cache_bnsd=k_cache,
        v_cache_bnsd=v_cache,
        block_table=block_table,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        max_seqlen=max(seq_lens),
        block_size=BLOCK,
        topk=4,
        init_blocks=0,
        local_blocks=0,
        disable_index_value=False,
        num_kv_chunks=num_kv_chunks,
    )


def attention_reference(inputs):
    """Float64 CPU attention over the valid tokens of each row.

    An empty row has no tokens and yields zeros. A sink adds ``q @ sink *
    sm_scale`` to the softmax denominator and never contributes a value.
    """
    q = inputs["q"].cpu().double()
    k_cache = inputs["k_cache_bnsd"].cpu().double()
    v_cache = inputs["v_cache_bnsd"].cpu().double()
    block_table = inputs["block_table"].cpu().long()
    sm_scale = HEAD_DIM**-0.5
    group = q.shape[1] // k_cache.shape[2]
    out = torch.zeros_like(q)
    for row, length in enumerate(inputs["seq_lens"].cpu().tolist()):
        if length == 0:
            continue
        blocks = block_table[row, : (length + BLOCK - 1) // BLOCK]
        k = k_cache[blocks].reshape(-1, k_cache.shape[2], HEAD_DIM)[:length]
        v = v_cache[blocks].reshape(-1, v_cache.shape[2], HEAD_DIM)[:length]
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        logits = torch.einsum("hd,lhd->hl", q[row], k) * sm_scale
        if inputs["sink"] is not None:
            sink_logit = torch.einsum("hd,hd->h", q[row], inputs["sink"].cpu().double())
            logits = torch.cat([logits, (sink_logit * sm_scale).unsqueeze(1)], dim=1)
        probs = torch.softmax(logits, dim=1)[:, :length]
        out[row] = torch.einsum("hl,lhd->hd", probs, v)
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_sink", [False, True])
def test_attention_padded_empty_row(dtype, with_sink):
    # Regression for #1337: the merge kernel produced NaN for a row without keys.
    from sgl_kernel_npu.operators.indexer import flash_decode_bnsd_with_topk_idx

    inputs = build_attention_inputs(dtype=dtype, with_sink=with_sink)
    o, topk_idx = flash_decode_bnsd_with_topk_idx(**inputs, impl="triton")
    o = o.cpu()
    topk_idx = topk_idx.cpu()
    empty = inputs["seq_lens"].cpu() == 0

    padded = o.float() * empty.float().view(-1, 1, 1)
    assert torch.count_nonzero(padded) == 0, "a row without keys must be zeros"
    assert (topk_idx[:, empty] == -1).all()
    assert (topk_idx[:, ~empty] >= 0).all()
    assert_accuracy(o, attention_reference(inputs).to(dtype), _ATTENTION_STANDARD)


# The merge kernel exists twice. The copy in ``indexer/flash_block_score_decode.py``
# has no public operator, so both are launched directly with crafted partial
# outputs.
MERGE_COPIES = [
    pytest.param(
        "sgl_kernel_npu.implementation.triton.indexer.flash_decode_bnsd_with_topk_idx",
        id="operator-module",
    ),
    pytest.param(
        "sgl_kernel_npu.indexer.flash_block_score_decode", id="indexer-module"
    ),
]
MERGE_BLOCK = 64
MERGE_CHUNKS = 4
_NAN = float("nan")
_NEG_INF = float("-inf")


def build_merge_inputs():
    """Partial chunk outputs for rows with 0, 4 and 3 valid chunks.

    A valid chunk may still hold no key: its LSE is ``-inf`` and its output is
    zeros. The lanes the merge must not read hold NaN, as ``torch.empty`` leaves
    them. Returns ``(o_chunks, lse_chunks, seq_lens, expected)``; the LSE is laid
    out ``[chunk, row, head]``.
    """
    torch.manual_seed(42)
    heads, dim = 2, 80
    seq_lens = (0, MERGE_BLOCK * 4, MERGE_BLOCK * 2 + 2)
    lse = torch.tensor(
        [
            [[_NAN, _NAN], [_NEG_INF, 0.25], [_NEG_INF, _NEG_INF]],
            [[_NAN, _NAN], [2.0, _NEG_INF], [0.5, _NEG_INF]],
            [[_NAN, _NAN], [1.5, -1.75], [3.25, _NEG_INF]],
            [[_NAN, _NAN], [_NEG_INF, -0.5], [_NAN, _NAN]],
        ]
    )
    o_chunks = torch.full((MERGE_CHUNKS, len(seq_lens), heads, dim), _NAN)
    o_chunks[:4, 1] = torch.randn(4, heads, dim)
    o_chunks[:3, 2] = torch.randn(3, heads, dim)
    # A chunk that holds no key weighs 0, so its output is left at 0.
    o_chunks = torch.where((lse == _NEG_INF).unsqueeze(-1), 0.0, o_chunks)
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32)

    expected = torch.zeros(len(seq_lens), heads, dim, dtype=torch.float64, device="cpu")
    lse_cpu = lse.cpu().double()
    o_cpu = o_chunks.cpu().double()
    for row, valid in ((1, 4), (2, 3)):
        row_lse = lse_cpu[:valid, row]
        # Any finite level divides the weights of a head the same way.
        top = row_lse.amax(dim=0)
        weight = torch.exp2(row_lse - torch.where(top > _NEG_INF, top, 0.0))
        no_key = (row_lse == _NEG_INF).unsqueeze(-1)
        o_row = torch.where(no_key, 0.0, o_cpu[:valid, row])
        merged = torch.einsum("ch,chd->hd", weight, o_row)
        expected[row] = merged / weight.sum(dim=0).clamp_min(2**-126).unsqueeze(1)
    return o_chunks, lse, seq_lens, expected


@pytest.mark.parametrize("module_name", MERGE_COPIES)
def test_attention_merge_without_keys(module_name):
    # Regression for #1337: exp2(-inf - -inf) spread NaN from an empty row and
    # from a leading chunk without keys over the later valid chunks.
    kernel = importlib.import_module(module_name)._merge_bnsd_attn_out_kernel
    o_chunks, lse, seq_lens, expected = build_merge_inputs()
    out = torch.full(expected.shape, _NAN, dtype=torch.float32)
    kernel[(expected.shape[0], expected.shape[1])](
        o_chunks,
        lse,
        seq_lens,
        out,
        expected.shape[-1],
        MERGE_BLOCK,
        *o_chunks.stride(),
        *lse.stride(),
        *out.stride(),
        NUM_KV_CHUNKS=MERGE_CHUNKS,
        num_warps=4,
        num_stages=2,
    )
    torch.npu.synchronize()
    assert_accuracy(out.cpu(), expected.float())
