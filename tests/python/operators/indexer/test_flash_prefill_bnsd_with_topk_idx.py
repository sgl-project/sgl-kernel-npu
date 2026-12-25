"""Public prefill API: independent data generation, accuracy, then performance."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.performance import check_performance

HEAD_DIM = 128
# MiniMax-M3 workload dimensions retained from the original tests (not runtime captures).
perf_shape = {"minimax-m3-80k", "minimax-m3-250k"}

# q lens, KV lengths, query grouping, index heads, KV heads, page size, topk
CASES = {
    "minimax-m3-80k": ((305,), (80817,), 64, 1, 1, 128, 16),
    "minimax-m3-250k": ((1536,), (251536,), 64, 1, 1, 128, 16),
    "packed": ((0, 5, 129, 40), (0, 700, 129, 4096), 16, 1, 1, 128, 16),
    "fresh": ((2048,), (2048,), 64, 1, 1, 128, 16),
    "single": ((1,), (1,), 1, 1, 1, 128, 1),
    "tail": ((37,), (300,), 10, 1, 1, 16, 4),
    "topk-gt-blocks": ((7,), (300,), 4, 1, 1, 128, 20),
    "page64": ((7,), (300,), 16, 1, 1, 64, 16),
    "empty": ((0,), (0,), 16, 1, 1, 128, 16),
    "kv-tail": ((129,), (257,), 16, 1, 1, 128, 8),
    "tie": ((37,), (300,), 16, 1, 1, 16, 4),
    "short": ((37,), (37,), 16, 1, 1, 16, 4),
    # MiniMax M3.1 Flash: 768 of 946 tokens cached. Append a synthetic fresh request.
    "prefix-packed": ((178, 129), (946, 129), 16, 1, 1, 128, 16),
    # One cached page, one new page, and a single token on the last page.
    "two-page-step": ((33,), (65,), 16, 1, 1, 32, 8),
    "gather-limit": ((65,), (129,), 16, 1, 1, 64, 8),
}


def generate_test_data(case, dtype=None, mode="encoded", topk=None):
    """NPU data: encoded ranks blocks; tie zeros Q; random tests attention."""
    q_lens, seq_lens, bsq, idx_heads, kv_heads, page, case_topk = CASES[case]
    topk = case_topk if topk is None else topk
    dtype = torch.bfloat16 if dtype is None else dtype
    torch.npu.manual_seed(42)
    total_q = sum(q_lens)
    blocks = max((length + page - 1) // page for length in seq_lens)
    requests = len(seq_lens)
    lengths = torch.tensor(q_lens, dtype=torch.long)
    cu = torch.tensor([0, *q_lens], dtype=torch.int32).cumsum(0)
    prefix = (torch.tensor(seq_lens) - lengths).repeat_interleave(lengths)
    within = torch.arange(total_q) - cu[:-1].repeat_interleave(lengths)
    q = torch.randn(total_q, idx_heads, HEAD_DIM, dtype=dtype)
    k = torch.randn(requests * blocks, page, kv_heads, HEAD_DIM, dtype=dtype)

    if mode == "encoded":
        block_id = torch.arange(blocks, dtype=torch.float32)
        block_id = block_id.repeat(requests)
        q.zero_()
        # 32 * block_id in two exact channels; 65536 would overflow FP16.
        q[..., :3] = torch.tensor([32.0, 8192.0, 1.0], dtype=dtype)
        k.zero_()
        k[..., 0] = (block_id % 256).view(-1, 1, 1)
        k[..., 1] = (block_id // 256).view(-1, 1, 1)
        k[..., 2] = -torch.arange(page, dtype=torch.float32).view(1, -1, 1)
    elif mode == "tie":
        q.zero_()
    elif mode != "random":
        raise ValueError(f"unknown mode: {mode}")

    req_to_token = torch.zeros(requests, blocks * page, dtype=torch.int32)
    # Nonidentity page mapping catches accidental use of logical page ids.
    pages = torch.arange(requests * blocks).flip(0).reshape(requests, blocks)
    k = k.flip(0).contiguous()
    req_to_token[:, ::page] = pages * page
    inputs = dict(
        q=q,
        k_cache_bnsd=k,
        cu_seqlens=cu,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        req_to_token=req_to_token,
        req_pool_indices=torch.arange(requests, dtype=torch.int32),
        block_size_q=bsq,
        block_size_k=page,
        topk=topk,
        sm_scale=HEAD_DIM**-0.5,
        per_query_seq_lens=(prefix + within + 1).to(torch.int32),
    )
    return inputs


def build_qblock_mappings(inputs):
    """Build caller-owned mappings independently of backend helpers."""
    cu, seq = inputs["cu_seqlens"].tolist(), inputs["seq_lens"].tolist()
    bsq, page = inputs["block_size_q"], inputs["block_size_k"]
    reqs = inputs["req_pool_indices"].tolist()
    rows = [
        (start, block, seq[r], end, reqs[r])
        for r, (start, end) in enumerate(zip(cu, cu[1:]))
        for block in range((end - start + bsq - 1) // bsq)
    ]
    # The Triton kernel reads these 1-D mappings contiguously, so unbind views
    # (stride = number of columns) must be materialized before being passed in.
    qstart, local, lengths, qend, req = (
        column.contiguous()
        for column in torch.tensor(rows, dtype=torch.int32).unbind(1)
    )
    cols = torch.arange((max(seq) + page - 1) // page) * page
    pages = inputs["req_to_token"][req.long()[:, None], cols] // page
    return qstart, local, lengths, qend, pages.int(), len(rows)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("score_type", ["max", "lse"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param("minimax-m3-80k", id="minimax-m3-prefill-80k"),
        pytest.param("minimax-m3-250k", id="minimax-m3-prefill-250k"),
        pytest.param("packed", id="packed-ragged-requests"),
        pytest.param("fresh", id="fresh-prefill-causal-mask"),
        pytest.param("single", id="edge-single-block"),
        pytest.param("tail", id="edge-query-tail-and-nonpow2-q-block"),
        pytest.param("topk-gt-blocks", id="edge-topk-greater-than-block-count"),
        pytest.param("page64", id="edge-page-size-64"),
        pytest.param("empty", id="all-empty"),
        pytest.param("kv-tail", id="partial-kv-block"),
    ],
)
def test_flash_prefill_bnsd_with_topk_idx(case, dtype, score_type):
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data(case, dtype=dtype)
    executor = check_accuracy(
        flash_prefill_bnsd_with_topk_idx,
        kwargs={**inputs, "score_type": score_type},
    )
    check_performance(
        executor,
        enable_perf=case in perf_shape
        and dtype == torch.bfloat16
        and score_type == "max",
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("topk", [0, 4, 32])
def test_fallback_without_per_query_seq_lens(topk):
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data("tail", topk=topk)
    inputs.pop("per_query_seq_lens")
    executor = check_accuracy(flash_prefill_bnsd_with_topk_idx, kwargs=inputs)
    if not executor.accuracy_checked:
        return
    result = executor()
    assert result.shape == (1, 37, topk)

    assert result.dtype == torch.int32
    if topk > 19:
        assert (result[..., 19:] == -1).all()


@pytest.mark.extra_checks
def test_prebuilt_qblock_mappings_match_built_in():
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data("packed")
    executor = check_accuracy(
        flash_prefill_bnsd_with_topk_idx,
        kwargs={**inputs, "qblock_mappings": build_qblock_mappings(inputs)},
    )
    if executor.accuracy_checked:
        built_in = flash_prefill_bnsd_with_topk_idx(**inputs, impl=executor.impl)
        assert_accuracy(executor(), built_in)


@pytest.mark.extra_checks
@pytest.mark.parametrize("score_type", ["max", "lse"])
def test_cached_and_fresh_query_positions(score_type):
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data("prefix-packed")
    inputs["qblock_mappings"] = build_qblock_mappings(inputs)
    inputs["score_type"] = score_type
    executor = check_accuracy(flash_prefill_bnsd_with_topk_idx, kwargs=inputs)
    if executor.accuracy_checked:
        # Scores increase with block ID. All visible blocks fit, including the
        # local block, so the appended slot must remain empty.
        indices = executor()[0]
        for row, last in ((0, 6), (127, 6), (128, 7), (177, 7), (178, 0), (306, 1)):
            assert indices[row].tolist() == list(range(last, -1, -1)) + [-1] * (
                16 - last
            )
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case,mode,expected",
    [
        pytest.param("tie", "tie", [0, 1, 2, 3, 18], id="tie-append-local"),
        pytest.param("tie", "encoded", [18, 17, 16, 15, -1], id="local-selected"),
        pytest.param("short", "encoded", [2, 1, 0, -1, -1], id="unfilled-slots"),
    ],
)
def test_topk_contract(case, mode, expected):
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data(case, mode=mode)
    executor = check_accuracy(flash_prefill_bnsd_with_topk_idx, kwargs=inputs)
    if executor.accuracy_checked:
        assert executor()[0, -1].tolist() == expected


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_query_longer_than_kv(impl):
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data("packed")
    inputs["seq_lens"][2] = 128
    with pytest.raises(ValueError, match=r"request 2.*q_len=129.*seq_len=128"):
        flash_prefill_bnsd_with_topk_idx(**inputs, impl=impl)


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize(
    "invalid", ["topk", "score_type", "length_dtype", "length_shape"]
)
def test_invalid_inputs(impl, invalid):
    from sgl_kernel_npu.operators.indexer import flash_prefill_bnsd_with_topk_idx

    inputs = generate_test_data("tail")
    if invalid == "topk":
        inputs["topk"] = 0
    elif invalid == "score_type":
        inputs["score_type"] = "sum"
    elif invalid == "length_dtype":
        inputs["per_query_seq_lens"] = inputs["per_query_seq_lens"].long()
    elif invalid == "length_shape":
        inputs["per_query_seq_lens"] = inputs["per_query_seq_lens"][:-1]
    with pytest.raises(AssertionError):
        flash_prefill_bnsd_with_topk_idx(**inputs, impl=impl)


@pytest.mark.extra_checks
@pytest.mark.parametrize("score_type", ["max", "lse"])
@pytest.mark.parametrize(
    "case,blocks_per_step",
    [
        pytest.param("kv-tail", 1, id="one-page-128"),
        pytest.param("two-page-step", 2, id="two-pages-32"),
        pytest.param("gather-limit", 2, id="limit-two-pages-64"),
    ],
)
def test_score_tiling(monkeypatch, score_type, case, blocks_per_step):
    """Check the single-page, multi-page and oversized gather paths."""
    from sgl_kernel_npu.operators.indexer import (
        flash_prefill_bnsd_indexer,
        flash_prefill_bnsd_with_topk_idx,
    )

    monkeypatch.setenv(
        "MINIMAX_NPU_PREFILL_SCORE_BLOCKS_PER_STEP", str(blocks_per_step)
    )
    inputs = generate_test_data(case)
    inputs["q"].zero_()
    inputs["q"][..., 0] = 1
    inputs["k_cache_bnsd"].zero_()
    page_size = inputs["block_size_k"]
    page = int(inputs["req_to_token"][0, page_size].item()) // page_size
    inputs["k_cache_bnsd"][page, :, :, 0] = 1
    inputs.update(sm_scale=1.0, score_type=score_type)
    executor = check_accuracy(flash_prefill_bnsd_with_topk_idx, kwargs=inputs)
    if not executor.accuracy_checked:
        return
    result = executor()
    # Row 0 sees a full page of zeros and a single logit of 1 on the next page.
    assert result[0, 0, :2].tolist() == ([1, 0] if score_type == "max" else [0, 1])
    fused = flash_prefill_bnsd_indexer(
        **inputs,
        v_cache_bnsd=torch.zeros_like(inputs["k_cache_bnsd"]),
        impl=executor.impl,
    )
    assert_accuracy(result, fused[1])
