"""Tests for looplm_dual_bank_sparse_attention.

CPU coverage (device-free): paged index resolution, TND row mapping, page
arithmetic, the torch_native reference vs an independent naive oracle, and a
bit-faithful CPU model of the fused kernel's fixed-reference softmax frame
(validates the device algorithm before hardware runs).

The whole module is skipped on any generation other than arch35.

NPU coverage (skipif-gated, arch35): the fused CCE kernel vs torch_native
through the public interface, edge/degeneration cases, rejections, the
performance baseline, and accuracy/performance comparisons against the
two-pass production pipeline (two Ascend sparse calls + npu_attention_update)
that the fused operator replaces.

Besides tolerance comparisons, the device section pins properties that hold
exactly and therefore need no tolerance at all: a single-candidate row must
return the pooled V row bit for bit, a strided pool must produce bit-identical
results to its dense twin, and a request's rows must not change with batch
composition (cumulative-ends ownership).
"""

import csv
import fnmatch
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sgl_kernel_npu.implementation.torch_native.attention.looplm_dual_bank_sparse_attention import (
    build_q_prefix,
    looplm_single_bank_sparse_attention,
    pages_for_length,
    q_prefix_from_ends,
    request_of_row_from_prefix,
    resolve_paged_indices,
)
from sgl_kernel_npu.operators.attention import build_loop_window_indices
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import get_skip_acc_check, make_executor
from tests.python.utils.performance import (
    benchmark_npu,
    check_performance,
    profile_case_name,
    write_result,
)
from tests.python.utils.standards import AccuracyStandard

# The fused CCE kernel and its torch_native reference model one operator that
# targets arch35 only, so the whole module stays off other generations.
pytestmark = pytest.mark.skipif(
    get_hardware().generation != Generation.ARCH35,
    reason="looplm_dual_bank_sparse_attention targets arch35 only",
)


def _scatter_pool(logical_rows, block_table, page_size, pool_pages):
    """Write each request's logical rows into a physical pool via its page table."""
    dim = logical_rows[0].shape[-1]
    pool = torch.zeros(pool_pages * page_size, dim)
    for b, rows in enumerate(logical_rows):
        for pos in range(rows.shape[0]):
            page = int(block_table[b, pos // page_size])
            pool[page * page_size + pos % page_size] = rows[pos]
    return pool


@pytest.mark.parametrize("page_size", [1, 4, 128])
def test_paged_matches_non_paged(page_size):
    # Two requests with unequal lengths share one pool through a NON-identity
    # page table: page ids are shuffled and interleaved between requests.
    torch.manual_seed(42)
    dim = 8
    lens = [2 * page_size + 1, page_size + 2]
    pages_per_req = [(length + page_size - 1) // page_size for length in lens]
    total_pages = sum(pages_per_req)
    perm = torch.randperm(total_pages + 1)  # +1 spare page, never mapped
    block_table = torch.zeros(2, max(pages_per_req), dtype=torch.int32)
    block_table[0, : pages_per_req[0]] = perm[: pages_per_req[0]].int()
    block_table[1, : pages_per_req[1]] = perm[pages_per_req[0] : total_pages].int()

    logical = [torch.randn(length, dim) for length in lens]
    pool = _scatter_pool(logical, block_table, page_size, int(perm.numel()))

    indices = torch.tensor(
        [[0, lens[0] - 1, -1], [0, lens[1] - 1, lens[1]]], dtype=torch.int32
    )
    request_of_row = torch.tensor([0, 1])
    rows, valid = resolve_paged_indices(
        indices, block_table, request_of_row, torch.tensor(lens), page_size
    )
    assert valid.tolist() == [[True, True, False], [True, True, False]]
    for t, b in enumerate(request_of_row.tolist()):
        for j in range(indices.shape[1]):
            if valid[t, j]:
                assert torch.equal(pool[rows[t, j]], logical[b][indices[t, j]])


def test_mask_rules_and_dummy_row():
    # -1, other negatives, and positions >= kv_len resolve to row 0 + invalid.
    block_table = torch.tensor([[3, 7, 5]], dtype=torch.int32)
    indices = torch.tensor([[-1, -5, 9, 10, 250, 1]], dtype=torch.int32)
    rows, valid = resolve_paged_indices(
        indices, block_table, torch.tensor([0]), torch.tensor([10]), 4
    )
    assert valid.tolist() == [[False, False, True, False, False, True]]
    assert rows[0, 0].item() == 0 and rows[0, 1].item() == 0
    assert rows[0, 2].item() == 5 * 4 + 1  # 9 -> page 2 -> table[0,2]=5
    assert rows[0, 3].item() == 0 and rows[0, 4].item() == 0  # dummy slot
    assert rows[0, 5].item() == 3 * 4 + 1  # 1 -> page 0 -> table[0,0]=3


def test_page_boundary_alignment():
    # Indices around page boundaries map to exact physical rows.
    block_table = torch.tensor([[5, 2, 9]], dtype=torch.int32)
    bs = 128
    indices = torch.tensor(
        [[0, bs - 1, bs, bs + 1, 2 * bs - 1, 2 * bs]], dtype=torch.int32
    )
    rows, valid = resolve_paged_indices(
        indices, block_table, torch.tensor([0]), torch.tensor([3 * bs]), bs
    )
    assert valid.all()
    assert rows[0].tolist() == [
        5 * bs,
        5 * bs + bs - 1,
        2 * bs,
        2 * bs + 1,
        2 * bs + bs - 1,
        9 * bs,
    ]


def test_per_request_kv_len_masking():
    # The same logical index is valid for one request and out of range for
    # another when their KV lengths differ.
    block_table = torch.tensor([[1, 0], [2, 0]], dtype=torch.int32)
    indices = torch.tensor([[3, 3], [3, 3]], dtype=torch.int32)
    rows, valid = resolve_paged_indices(
        indices, block_table, torch.tensor([0, 1]), torch.tensor([8, 2]), 2
    )
    assert valid.tolist() == [[True, True], [False, False]]
    assert rows[0].tolist() == [0 * 2 + 1, 0 * 2 + 1]  # 3 -> page 1 -> table[0,1]=0
    assert rows[1].tolist() == [0, 0]


def test_q_prefix_construction():
    assert build_q_prefix(torch.tensor([3, 5])).tolist() == [0, 3, 8]


@pytest.mark.parametrize(
    "q_lens,expected",
    [
        ([5], [0, 0, 0, 0, 0]),  # batch 1
        ([3, 5], [0, 0, 0, 1, 1, 1, 1, 1]),  # batch 2, unequal
        ([5, 3], [0, 0, 0, 0, 0, 1, 1, 1]),  # unequal, reversed
        ([1, 1, 1], [0, 1, 2]),  # decode without spec tokens
        ([2, 1, 2], [0, 0, 1, 2, 2]),  # MTP-style mixed lengths
        ([3, 0, 5], [0, 0, 0, 2, 2, 2, 2, 2]),  # zero-length request skipped
    ],
)
def test_request_of_row(q_lens, expected):
    q_prefix = build_q_prefix(torch.tensor(q_lens))
    got = request_of_row_from_prefix(q_prefix, sum(q_lens))
    assert got.tolist() == expected


def test_request_of_row_padding_rows():
    # DP padding: T exceeds sum(q_lens); padding rows clamp to the last
    # request so reads stay in range (outputs are discarded anyway).
    q_prefix = build_q_prefix(torch.tensor([3, 5]))
    got = request_of_row_from_prefix(q_prefix, 10)
    assert got.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]


def test_last_row_boundaries():
    # The first/last row of every request must map to that request.
    q_prefix = build_q_prefix(torch.tensor([3, 5, 2]))
    got = request_of_row_from_prefix(q_prefix, 10)
    assert got[2].item() == 0  # last row of request 0
    assert got[3].item() == 1  # first row of request 1
    assert got[7].item() == 1  # last row of request 1
    assert got[8].item() == 2  # first row of request 2
    assert got[-1].item() == 2  # last row overall


def test_prefix_to_resolution_end_to_end():
    # b(t) from the prefix sum feeds V1.3's resolver: each row must use its
    # own request's page table and kv_len.
    q_prefix = build_q_prefix(torch.tensor([2, 1]))
    block_table = torch.tensor([[4, 0], [7, 0]], dtype=torch.int32)
    indices = torch.tensor([[1], [1], [1]], dtype=torch.int32)
    rows, valid = resolve_paged_indices(
        indices,
        block_table,
        request_of_row_from_prefix(q_prefix, 3),
        torch.tensor([8, 2]),
        4,
    )
    assert rows.tolist() == [[4 * 4 + 1], [4 * 4 + 1], [7 * 4 + 1]]
    assert valid.all()


def test_pages_for_length():
    cases = [
        (1, 128, 1),
        (127, 128, 1),
        (128, 128, 1),
        (129, 128, 2),
        (8192, 128, 64),
        (1048575, 128, 8192),  # 1M - 1: 8191 full pages + a 127-row tail
        (1048576, 128, 8192),  # exactly 1M: divisible
        (1048577, 128, 8193),
        (1048576, 1, 1048576),  # degenerate page size
    ]
    for kv_len, bs, expected in cases:
        assert pages_for_length(kv_len, bs) == expected


@pytest.mark.parametrize("kv_len", [128, 8192, 1048576])
def test_scale_boundaries(kv_len):
    # Probe first/last valid and first invalid indices at three scales: one
    # page (128), the old SFA pool ceiling (8192), and the GLM-5.4 target
    # (1M). Expectations use independent per-index Python arithmetic.
    bs = 128
    npages = pages_for_length(kv_len, bs)
    # Pin to CPU: the public-interface conftest switches the default device to
    # NPU, and a CPU generator is not valid for an NPU randperm. This is a
    # pure index-arithmetic test, so keep every tensor on CPU explicitly.
    gen = torch.Generator(device="cpu").manual_seed(42)
    block_table = torch.randperm(npages, generator=gen, device="cpu")
    block_table = block_table.to(torch.int32).unsqueeze(0)
    probes = [0, kv_len - 1, kv_len, kv_len + 127, -1]
    rows, valid = resolve_paged_indices(
        torch.tensor([probes], dtype=torch.int32, device="cpu"),
        block_table,
        torch.tensor([0], device="cpu"),
        torch.tensor([kv_len], device="cpu"),
        bs,
    )
    assert valid[0].tolist() == [True, True, False, False, False]
    for j, probe in enumerate(probes[:2]):
        expected = int(block_table[0, probe // bs]) * bs + probe % bs
        assert rows[0, j].item() == expected
    assert rows[0, 2:].tolist() == [0, 0, 0]


def test_tail_page_masking():
    # kv_len one short of a full tail page: the last page holds 127 valid
    # rows (offsets 0..126); offset 127 and beyond are out of range.
    bs = 128
    kv_len = 1048575
    block_table = torch.arange(pages_for_length(kv_len, bs), dtype=torch.int32)
    block_table = block_table.unsqueeze(0)
    tail_start = 8191 * bs
    probes = [tail_start, kv_len - 1, kv_len, kv_len + 1]
    rows, valid = resolve_paged_indices(
        torch.tensor([probes], dtype=torch.int32),
        block_table,
        torch.tensor([0]),
        torch.tensor([kv_len]),
        bs,
    )
    assert valid[0].tolist() == [True, True, False, False]
    assert rows[0, 0].item() == tail_start  # identity table: tail page start
    assert rows[0, 1].item() == tail_start + 126
    assert rows[0, 2:].tolist() == [0, 0]


def test_physical_row_int32_headroom():
    # The kernel will compute rows in 32 bits; verify the formula stays
    # exact with page ids far beyond any realistic pool (10M pages).
    bs = 128
    big_page = 10_000_000
    rows, valid = resolve_paged_indices(
        torch.tensor([[5]], dtype=torch.int32),
        torch.tensor([[big_page]], dtype=torch.int32),
        torch.tensor([0]),
        torch.tensor([bs]),
        bs,
    )
    assert valid.item()
    assert rows.item() == big_page * bs + 5
    assert rows.item() < 2**31


# ---------------------------------------------------------------------------
# V2.4/V2.5: data generator, independent naive oracle, accuracy cases.
# ---------------------------------------------------------------------------

# Both sides cast ``out`` to bf16, so the comparison sees two roundings of
# nearly identical fp32 values: the kernel's bf16 P cast moves the numerator
# by at most 2**-9 (0.2%) relative and the final bf16 rounding by at most
# another 2**-9, i.e. <=0.6% worst case. 2e-2 keeps a 3x margin over that
# bound while being 2.5x tighter than the shared 5e-2 default.
_STD = {
    "torch.float32": AccuracyStandard(atol=1e-4, rtol=1e-4),
    "torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2),
}


def _draw_values(shape, dtype, profile):
    """Input magnitudes, so the accuracy cases do not all see N(0, 1).

    ``normal``   N(0, 1) (the previous behaviour);
    ``uniform``  U(-2, 2), no tails;
    ``outlier``  N(0, 1) with 1% of entries at 8x (activation outliers);
    ``large``    4 x N(0, 1): production-scale scores grow to ~85, so most
                 candidates underflow unless the row max is subtracted first,
                 while staying inside the kernel's documented envelope (logits
                 within ~80 of the reference tile max). A larger factor would
                 overflow the kernel's fixed-reference exp, a known limit
                 rather than a defect this test is meant to catch.
    """
    if profile == "normal":
        return torch.randn(shape, dtype=dtype)
    if profile == "uniform":
        return torch.empty(shape, dtype=dtype).uniform_(-2.0, 2.0)
    if profile == "large":
        return torch.randn(shape, dtype=dtype) * 4
    if profile == "outlier":
        base = torch.randn(shape, dtype=dtype)
        spikes = torch.rand(shape) < 0.01
        return torch.where(spikes, base * 8, base)
    raise ValueError(f"unknown profile {profile!r}")


def generate_dual_bank_data(
    q_lens,
    kv_lens,
    *,
    heads=4,
    d=32,
    dr=16,
    topk=8,
    window=4,
    page_size=4,
    seed=42,
    mask_all_rows=(),
    pad_rows=0,
    separate_current_table=False,
    dtype=torch.bfloat16,
    profile="normal",
    index_span=None,
):
    """Random dual-bank inputs on a shared NON-identity page table.

    ``mask_all_rows`` lists row ids whose top-k AND window indices are all
    -1 (fully masked). Window indices come from the public helper applied to
    each row's sequence position (the last q_len positions of its request).
    ``pad_rows`` appends DP/graph-style padding rows past the real token
    count: their index rows hold plausible values (valid-looking top-k, a
    window ending at position 0) that the operator must mask away.
    ``separate_current_table`` gives bank 2 its own page table (an unrelated
    permutation of the same pool), the hybrid-SWA layout where the two banks
    own independent page-id spaces.
    ``profile`` selects the value distribution (see ``_draw_values``).
    ``index_span`` restricts how much of the pool a top-k row may select from,
    as a fraction of ``kv_len``: the rest of the row stays -1, so entry-level
    masking is exercised rather than only fully masked tiles.
    """
    torch.manual_seed(seed)
    batch, tokens = len(q_lens), sum(q_lens)
    pages_per_req = [pages_for_length(length, page_size) for length in kv_lens]
    max_pages = max(pages_per_req)
    total_pages = sum(pages_per_req) + 1  # +1 spare page, never mapped
    perm = torch.randperm(total_pages)
    block_table = torch.zeros(batch, max_pages, dtype=torch.int32)
    offset = 0
    for b in range(batch):
        block_table[b, : pages_per_req[b]] = perm[
            offset : offset + pages_per_req[b]
        ].int()
        offset += pages_per_req[b]
    pool_pages = int(perm.numel())
    data = {
        "query": _draw_values((tokens, heads, d), dtype, profile),
        "query_rope": _draw_values((tokens, heads, dr), dtype, profile),
        "prefix_kv": _draw_values((pool_pages, page_size, 1, d), dtype, profile),
        "prefix_kr": _draw_values((pool_pages, page_size, 1, dr), dtype, profile),
        "current_kv": _draw_values((pool_pages, page_size, 1, d), dtype, profile),
        "current_kr": _draw_values((pool_pages, page_size, 1, dr), dtype, profile),
        "block_table": block_table,
        # Operator contract: CUMULATIVE query lengths, inclusive row ends (the
        # last entry is the real row count). Every key of this dict is forwarded
        # to the operator as a keyword by check_accuracy, so it holds operator
        # parameters only.
        "actual_seq_qlen": torch.tensor(q_lens, dtype=torch.int64)
        .cumsum(0)
        .to(torch.int32),
        "actual_seq_lengths_kv": torch.tensor(kv_lens, dtype=torch.int32),
        "scale": 1.0 / 16.0,
    }
    if separate_current_table:
        # The two banks own independent page-id spaces (hybrid SWA: the current
        # layer lives in the window sub-pool). Use a second, unrelated
        # permutation so a kernel that ignores the current table reads other
        # pages and the accuracy check fails.
        current_perm = torch.randperm(total_pages)
        current_table = torch.zeros(batch, max_pages, dtype=torch.int32)
        offset = 0
        for b in range(batch):
            current_table[b, : pages_per_req[b]] = current_perm[
                offset : offset + pages_per_req[b]
            ].int()
            offset += pages_per_req[b]
        data["current_block_table"] = current_table
    request_of_row = request_of_row_from_prefix(
        q_prefix_from_ends(data["actual_seq_qlen"]), tokens
    )
    topk_indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    for t in range(tokens):
        if t in mask_all_rows:
            continue
        b = int(request_of_row[t])
        span = int(kv_lens[b])
        if index_span is not None:
            span = max(1, int(span * index_span))
        n = min(topk, span)
        topk_indices[t, 0, :n] = torch.randperm(span)[:n].int()
    data["topk_indices"] = topk_indices
    positions = torch.cat(
        [torch.arange(int(kl) - int(ql), int(kl)) for ql, kl in zip(q_lens, kv_lens)]
    )
    window_indices = build_loop_window_indices(positions, window)
    for t in mask_all_rows:
        window_indices[t] = -1
    data["window_indices"] = window_indices
    if pad_rows:
        # Padding rows: garbage-but-plausible content. The top-k rows hold
        # valid-looking zeros and the window rows end at position 0, so an
        # operator that failed to mask them would produce normal-looking
        # attention over the last request's first tokens.
        pad_query = _draw_values((pad_rows, heads, d), dtype, profile)
        pad_rope = _draw_values((pad_rows, heads, dr), dtype, profile)
        pad_topk = torch.zeros(pad_rows, 1, topk, dtype=torch.int32)
        pad_window = build_loop_window_indices(
            torch.zeros(pad_rows, dtype=torch.long), window
        )
        data["query"] = torch.cat([data["query"], pad_query])
        data["query_rope"] = torch.cat([data["query_rope"], pad_rope])
        data["topk_indices"] = torch.cat([data["topk_indices"], pad_topk])
        data["window_indices"] = torch.cat([data["window_indices"], pad_window])
    return data


def _naive_union_softmax(data, banks, request_of_row=None):
    """Independent oracle: per-token single-pass softmax over the union of
    both banks' valid KV. Python-side row resolution, no shared code with
    the reference's resolve_paged_indices / two-pass LSE merge.
    ``request_of_row`` overrides the derived ownership (hand-pinned cases).
    """
    query, query_rope = data["query"], data["query_rope"]
    tokens, heads, d = query.shape
    page_size = data["prefix_kv"].shape[1]
    kv_lens = data["actual_seq_lengths_kv"].long()
    block_table = data["block_table"]
    if request_of_row is None:
        request_of_row = request_of_row_from_prefix(
            q_prefix_from_ends(data["actual_seq_qlen"]), tokens
        )
    q = torch.cat([query.float(), query_rope.float()], dim=-1)
    out = torch.zeros(tokens, heads, d)
    maxs = torch.full((tokens, heads), float("-inf"))
    sums = torch.zeros(tokens, heads)
    real_rows = int(data["actual_seq_qlen"][-1])  # cumulative: last end
    for t in range(tokens):
        if t >= real_rows:
            continue  # padding row: stays out=0 / max=-inf / sum=0
        b = int(request_of_row[t])
        keys, values = [], []
        for kv, kr, indices, table in banks:
            kv_flat = kv.reshape(-1, kv.shape[-1]).float()
            kr_flat = kr.reshape(-1, kr.shape[-1]).float()
            rows = [
                int(table[b, j // page_size]) * page_size + j % page_size
                for j in indices[t].reshape(-1).tolist()
                if 0 <= j < int(kv_lens[b])
            ]
            if rows:
                rows_t = torch.tensor(rows)
                keys.append(torch.cat([kv_flat[rows_t], kr_flat[rows_t]], dim=-1))
                values.append(kv_flat[rows_t])
        if not keys:
            continue
        k = torch.cat(keys)
        v = torch.cat(values)
        scores = (q[t] @ k.T) * data["scale"]
        m = scores.amax(dim=-1)
        p = torch.exp(scores - m.unsqueeze(-1))
        s = p.sum(dim=-1)
        out[t] = (p @ v) / s.unsqueeze(-1)
        maxs[t] = m
        sums[t] = s
    return out.to(query.dtype), maxs.unsqueeze(0), sums.unsqueeze(0)


def _call_public(data, impl="torch_native", **kwargs):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    return looplm_dual_bank_sparse_attention(
        data["query"],
        data["query_rope"],
        data["prefix_kv"],
        data["prefix_kr"],
        data["current_kv"],
        data["current_kr"],
        data["topk_indices"],
        data["window_indices"],
        data["block_table"],
        data["actual_seq_qlen"],
        data["actual_seq_lengths_kv"],
        data["scale"],
        impl=impl,
        current_block_table=data.get("current_block_table"),
        **kwargs,
    )


def _naive_dual(data):
    return _naive_union_softmax(
        data,
        [
            (
                data["prefix_kv"],
                data["prefix_kr"],
                data["topk_indices"],
                data["block_table"],
            ),
            (
                data["current_kv"],
                data["current_kr"],
                data["window_indices"],
                data.get("current_block_table", data["block_table"]),
            ),
        ],
    )


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            dict(
                q_lens=[2, 3],
                kv_lens=[9, 13],
                heads=4,
                d=32,
                dr=16,
                topk=8,
                window=4,
                page_size=4,
            ),
            id="small-mixed-batch",
        ),
        pytest.param(
            dict(
                q_lens=[1, 1],
                kv_lens=[5, 7],
                heads=2,
                d=16,
                dr=8,
                topk=4,
                window=2,
                page_size=1,
            ),
            id="page-size-1",
        ),
        pytest.param(
            dict(
                q_lens=[2, 1],
                kv_lens=[3000, 2600],
                heads=64,
                d=512,
                dr=64,
                topk=2048,
                window=128,
                page_size=128,
            ),
            id="production-shape",  # GLM-5.4 surrogate dims (design doc Part I)
        ),
        pytest.param(
            dict(
                q_lens=[2, 3],
                kv_lens=[9, 13],
                heads=4,
                d=32,
                dr=16,
                topk=8,
                window=4,
                page_size=4,
                separate_current_table=True,
            ),
            id="separate-block-tables",
        ),
        pytest.param(
            dict(
                q_lens=[1, 2, 1],
                kv_lens=[300, 129, 1],
                heads=8,
                d=64,
                dr=16,
                topk=64,
                window=8,
                page_size=4,
                profile="large",
            ),
            id="large-logits-mixed-shapes",
        ),
        pytest.param(
            dict(
                q_lens=[2, 1],
                kv_lens=[300, 200],
                heads=4,
                d=32,
                dr=16,
                topk=8,
                window=4,
                page_size=4,
                index_span=0.02,
            ),
            id="mostly-masked-topk",
        ),
        pytest.param(
            dict(
                q_lens=[1],
                kv_lens=[4096],
                heads=2,
                d=16,
                dr=8,
                topk=4,
                window=2,
                page_size=128,
                seed=5,
                profile="outlier",
            ),
            id="long-kv-outlier",
        ),
    ],
)
def test_dual_bank_matches_naive(cfg):
    data = generate_dual_bank_data(**cfg)
    assert_accuracy(_call_public(data), _naive_dual(data), standard=_STD)


def test_single_bank_matches_naive():
    data = generate_dual_bank_data(q_lens=[2, 2], kv_lens=[11, 6], page_size=4)
    out, m, s = looplm_single_bank_sparse_attention(
        data["query"],
        data["query_rope"],
        data["prefix_kv"],
        data["prefix_kr"],
        data["topk_indices"],
        data["block_table"],
        data["actual_seq_qlen"],
        data["actual_seq_lengths_kv"],
        data["scale"],
    )
    ref = _naive_union_softmax(
        data,
        [
            (
                data["prefix_kv"],
                data["prefix_kr"],
                data["topk_indices"],
                data["block_table"],
            )
        ],
    )
    assert_accuracy((out, m.unsqueeze(0), s.unsqueeze(0)), ref, standard=_STD)


def test_masked_rows_return_zero():
    data = generate_dual_bank_data(q_lens=[3], kv_lens=[8], mask_all_rows=(1,))
    out, m, s = _call_public(data)
    assert_accuracy((out, m, s), _naive_dual(data), standard=_STD)
    assert out[1].abs().max().item() == 0
    assert s[0, 1].abs().max().item() == 0
    assert torch.isinf(m[0, 1]).all() and (m[0, 1] < 0).all()


def test_empty_bank2_degenerates_to_single_bank():
    data = generate_dual_bank_data(q_lens=[2, 1], kv_lens=[10, 7], page_size=2)
    data["window_indices"] = torch.full_like(data["window_indices"], -1)
    out, m, s = _call_public(data)
    single = looplm_single_bank_sparse_attention(
        data["query"],
        data["query_rope"],
        data["prefix_kv"],
        data["prefix_kr"],
        data["topk_indices"],
        data["block_table"],
        data["actual_seq_qlen"],
        data["actual_seq_lengths_kv"],
        data["scale"],
    )
    assert_accuracy(
        (out, m, s),
        (single[0], single[1].unsqueeze(0), single[2].unsqueeze(0)),
        standard=_STD,
    )


def test_window_crossing_sequence_start():
    # positions 0..2 with window 4: every row's window has leading -1s.
    data = generate_dual_bank_data(q_lens=[3], kv_lens=[3], window=4, page_size=2)
    assert (data["window_indices"][0, 0, :3] == -1).all()
    assert_accuracy(_call_public(data), _naive_dual(data), standard=_STD)


def test_zero_tokens():
    data = generate_dual_bank_data(q_lens=[0, 0], kv_lens=[5, 3], page_size=2)
    out, m, s = _call_public(data)
    assert out.shape[0] == 0 and m.shape[1] == 0 and s.shape[1] == 0


def test_build_loop_window_indices():
    got = build_loop_window_indices(torch.tensor([0, 5]), 4)
    assert got.dtype == torch.int32 and got.shape == (2, 1, 4)
    assert got[0, 0].tolist() == [-1, -1, -1, 0]
    assert got[1, 0].tolist() == [2, 3, 4, 5]


def test_structure_rejections():
    data = generate_dual_bank_data(q_lens=[2], kv_lens=[6])
    # One entry per block-table row, whatever the values hold.
    with pytest.raises(ValueError, match="one entry per block_table row"):
        _call_public(
            {**data, "actual_seq_qlen": torch.tensor([2, 2], dtype=torch.int32)}
        )
    with pytest.raises(ValueError, match="scale"):
        _call_public({**data, "scale": -1.0})
    # The current bank's table must be int32 and share block_table's batch; its
    # width is free (the SWA sub-pool table is narrower).
    with pytest.raises(ValueError, match="current_block_table"):
        _call_public(
            {**data, "current_block_table": torch.zeros(2, 4, dtype=torch.int32)}
        )
    with pytest.raises(ValueError, match="current_block_table"):
        _call_public(
            {**data, "current_block_table": torch.zeros(1, 4, dtype=torch.int64)}
        )


def test_padding_rows_masked():
    # DP/graph-padded TND buffer: trailing rows past sum(actual_seq_qlen) are
    # legal inputs; every impl computes them with clamped reads and masks
    # their outputs to out=0 / max=-inf / sum=0.
    data = generate_dual_bank_data(
        q_lens=[2, 2], kv_lens=[11, 6], page_size=4, pad_rows=3
    )
    assert data["query"].shape[0] == 7
    assert data["actual_seq_qlen"].tolist() == [2, 4]  # cumulative row ends
    assert int(data["actual_seq_qlen"][-1]) == 4
    out, m, s = _call_public(data)
    assert_accuracy((out, m, s), _naive_dual(data), standard=_STD)
    assert out[4:].abs().max().item() == 0
    assert s[0, 4:].abs().max().item() == 0
    assert torch.isinf(m[0, 4:]).all() and (m[0, 4:] < 0).all()
    # Real rows are unaffected by the padding. Compared within tolerance
    # rather than bitwise: the batched kernels may tile T=7 and T=4
    # differently on device, which is legal and unrelated to masking.
    real = generate_dual_bank_data(q_lens=[2, 2], kv_lens=[11, 6], page_size=4)
    out_real, m_real, s_real = _call_public(real)
    assert_accuracy(
        (out[:4], m[:, :4], s[:, :4]), (out_real, m_real, s_real), standard=_STD
    )


def test_structure_allows_trailing_padding():
    # actual_seq_qlen[-1] < T is legal padding. The last end lives on device
    # and is never read on the host (no sync, graph-safe): an end past T just
    # makes every row a real row. Only the entry COUNT is a structural check.
    data = generate_dual_bank_data(q_lens=[2], kv_lens=[6], pad_rows=2)
    assert data["actual_seq_qlen"].tolist() == [2]
    out, m, s = _call_public(data)  # must not raise
    assert out.shape[0] == 4 and out[2:].abs().max().item() == 0
    with pytest.raises(ValueError, match="one entry per block_table row"):
        _call_public(
            {**data, "actual_seq_qlen": torch.tensor([2, 2], dtype=torch.int32)}
        )


# ---------------------------------------------------------------------------
# Cumulative query lengths: the operator contract, and its equivalence with
# the raw-length prefix sum the adapter used to build on device.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw", [[2, 1], [3, 5], [2, 0, 2], [0, 0], [64], [1, 1, 1], [2, 1, 0, 0]]
)
def test_cumulative_ends_match_raw_prefix_sum(raw):
    """``q_prefix_from_ends(cumsum(raw)) == build_q_prefix(raw)``: the array
    the kernel now reads directly IS the one the old adapter computed."""
    raw_t = torch.tensor(raw, dtype=torch.int32)
    ends = raw_t.cumsum(0).to(torch.int32)
    assert torch.equal(q_prefix_from_ends(ends), build_q_prefix(raw_t))


def test_cumulative_contract_row_ownership():
    """Hand-pinned ownership: request b owns rows [ends[b-1], ends[b]); rows
    at or past the last end are padding.

    The request ids are written out by hand, so this pins the cumulative
    meaning itself rather than comparing two derivations of it. Request 0 has
    a 5-token KV and request 1 a 300-token one, so a swapped or shifted row
    reads the other request's pool through the other page-table row.
    """
    data = generate_dual_bank_data(
        q_lens=[1, 2],
        kv_lens=[5, 300],
        heads=4,
        d=32,
        dr=16,
        topk=8,
        window=4,
        page_size=4,
        pad_rows=2,
        seed=3,
    )
    assert data["actual_seq_qlen"].tolist() == [1, 3]  # cumulative, not raw [1, 2]
    got = _call_public(data)
    right = _naive_union_softmax(data, _BANKS(data), torch.tensor([0, 1, 1, 1, 1]))
    assert_accuracy(got, right, standard=_STD)
    # The pin has teeth: any other ownership gives a different real-row result.
    for wrong in ([1, 0, 0, 0, 0], [0, 0, 1, 1, 1], [1, 1, 0, 0, 0]):
        other = _naive_union_softmax(data, _BANKS(data), torch.tensor(wrong))
        assert not torch.allclose(got[0][:3].float(), other[0][:3].float())


def _BANKS(data):
    return [
        (
            data["prefix_kv"],
            data["prefix_kr"],
            data["topk_indices"],
            data["block_table"],
        ),
        (
            data["current_kv"],
            data["current_kr"],
            data["window_indices"],
            data.get("current_block_table", data["block_table"]),
        ),
    ]


def test_return_stats_out_is_identical():
    """``return_stats=False`` returns ``out`` alone, bit-identical to the
    ``out`` of the 3-tuple, padding rows included."""
    data = generate_dual_bank_data(
        q_lens=[2, 2], kv_lens=[11, 6], page_size=4, pad_rows=1
    )
    out, m, s = _call_public(data)
    only = _call_public(data, return_stats=False)
    assert isinstance(only, torch.Tensor)
    assert torch.equal(only, out)
    assert out[4:].abs().max().item() == 0


def test_fixture_keys_are_operator_parameters():
    """Every key of the generated dict is forwarded to the operator as a
    keyword by ``check_accuracy(kwargs=data)``: a bookkeeping key that the
    operator does not accept fails every device accuracy case with
    ``TypeError: unexpected keyword argument`` (seen in CI for ``q_lens``)."""
    import inspect

    from sgl_kernel_npu.operators.attention import (
        looplm_dual_bank_sparse_attention as operator,
    )

    accepted = set(inspect.signature(operator).parameters)
    for cfg in (
        dict(q_lens=[2, 1], kv_lens=[300, 200]),
        dict(q_lens=[2, 1], kv_lens=[300, 200], separate_current_table=True),
        dict(q_lens=[2, 2], kv_lens=[11, 6], pad_rows=3, page_size=4),
    ):
        data = generate_dual_bank_data(**cfg)
        assert set(data) <= accepted, set(data) - accepted
        operator(**data, impl="torch_native")  # forwards as-is, no extra key


# ---------------------------------------------------------------------------
# Kernel-frame model: bit-faithful CPU validation of the fused kernel's
# fixed-reference softmax algorithm (no NPU required).
# ---------------------------------------------------------------------------

_MASKED_BIAS = -3.402823466e38  # -FLT_MAX, the kernel's masked-candidate bias


def _kernel_frame_model(data, tile):
    """CPU model of the fused kernel's online-softmax frame, tile by tile.

    Replicates the device algorithm exactly: the exp reference is the row max
    of the first tile with any valid candidate (tracked per row through a
    sentinel-initialized slot; tiles before it are fully masked and use 0,
    which is safe because their probabilities are all exp(-FLT_MAX) = 0),
    masked candidates carry the -FLT_MAX bias, probabilities are cast to
    bf16 before the PV accumulation while the denominator keeps fp32, and
    the job-end fold converts the denominator into the global-max frame.
    Fully masked rows yield out=0 / max=-inf / sum=0. Compared against the
    independent references to validate the algorithm before device runs.
    """
    query, query_rope = data["query"], data["query_rope"]
    tokens, heads, d = query.shape
    page_size = data["prefix_kv"].shape[1]
    kv_lens = data["actual_seq_lengths_kv"].long()
    request_of_row = request_of_row_from_prefix(
        q_prefix_from_ends(data["actual_seq_qlen"]), tokens
    )
    q = torch.cat([query.float(), query_rope.float()], dim=-1)
    out = torch.zeros(tokens, heads, d)
    maxs = torch.full((tokens, heads), float("-inf"))
    sums = torch.zeros(tokens, heads)
    real_rows = int(data["actual_seq_qlen"][-1])  # cumulative: last end
    for t in range(tokens):
        b = int(request_of_row[t])
        padding = t >= real_rows  # kernel forces the bias fully masked
        banks = [
            (
                data["prefix_kv"],
                data["prefix_kr"],
                data["topk_indices"][t, 0],
                data["block_table"],
            ),
            (
                data["current_kv"],
                data["current_kr"],
                data["window_indices"][t, 0],
                data.get("current_block_table", data["block_table"]),
            ),
        ]
        kv_flat = [kv.reshape(-1, kv.shape[-1]).float() for kv, _, _, _ in banks]
        kr_flat = [kr.reshape(-1, kr.shape[-1]).float() for _, kr, _, _ in banks]
        ref_state = torch.full((heads,), _MASKED_BIAS)  # sentinel = unset
        den = torch.zeros(heads)
        acc = torch.zeros(heads, d)
        tile_maxes = []
        for bank, (_, _, indices, table) in enumerate(banks):
            for start in range(0, indices.numel(), tile):
                idx = indices[start : start + tile].long()
                valid = (idx >= 0) & (idx < kv_lens[b]) & (not padding)
                rows = torch.zeros(idx.numel(), dtype=torch.long)
                if valid.any():
                    page = (idx[valid] // page_size).clamp(max=table.shape[1] - 1)
                    rows[valid] = (
                        table[b].long()[page] * page_size + idx[valid] % page_size
                    )
                k = torch.cat([kv_flat[bank][rows], kr_flat[bank][rows]], dim=-1)
                x = (q[t] @ k.T) * data["scale"]
                x = torch.where(valid.unsqueeze(0), x, torch.full_like(x, _MASKED_BIAS))
                tile_max = x.amax(dim=-1)
                tile_maxes.append(tile_max)
                # Reference state machine: the first non-empty tile's row max
                # becomes the reference; tiles before it are fully masked, so
                # their reference (0) never produces a nonzero probability.
                tile_empty = tile_max == _MASKED_BIAS
                ref_unset = ref_state == _MASKED_BIAS
                ref = torch.where(
                    ref_unset,
                    torch.where(tile_empty, torch.zeros_like(tile_max), tile_max),
                    ref_state,
                )
                ref_state = torch.where(
                    ref_unset, torch.where(tile_empty, ref_state, tile_max), ref_state
                )
                p = torch.exp(x - ref.unsqueeze(-1))
                den = den + p.sum(dim=-1)
                acc = acc + p.to(torch.bfloat16).float() @ kv_flat[bank][rows]
        m_g = torch.stack(tile_maxes).amax(dim=0)
        empty = m_g == _MASKED_BIAS
        rcp = torch.where(den > 0, 1.0 / den, torch.zeros_like(den))
        out[t] = acc * rcp.unsqueeze(-1)
        maxs[t] = torch.where(empty, torch.full_like(m_g, float("-inf")), m_g)
        sums[t] = torch.where(
            empty, torch.zeros_like(den), den * torch.exp(ref_state - m_g)
        )
    return out.to(query.dtype), maxs.unsqueeze(0), sums.unsqueeze(0)


@pytest.mark.parametrize(
    "tile,cfg",
    [
        pytest.param(
            4,
            dict(
                q_lens=[2, 3],
                kv_lens=[9, 13],
                heads=4,
                d=32,
                dr=16,
                topk=8,
                window=4,
                page_size=4,
            ),
            id="small-mixed-batch",
        ),
        pytest.param(
            4,
            dict(
                q_lens=[3],
                kv_lens=[3],
                heads=4,
                d=32,
                dr=16,
                topk=8,
                window=4,
                page_size=2,
            ),
            id="window-crosses-start",
        ),
        pytest.param(
            4,
            dict(
                q_lens=[3],
                kv_lens=[8],
                heads=4,
                d=32,
                dr=16,
                topk=8,
                window=4,
                page_size=4,
                mask_all_rows=(1,),
            ),
            id="masked-row",
        ),
        pytest.param(
            128,
            dict(
                q_lens=[2, 1],
                kv_lens=[3000, 2600],
                heads=64,
                d=512,
                dr=64,
                topk=2048,
                window=128,
                page_size=128,
            ),
            id="production-shape",
        ),
    ],
)
def test_kernel_frame_model_matches_reference(tile, cfg):
    data = generate_dual_bank_data(**cfg)
    assert_accuracy(_kernel_frame_model(data, tile), _call_public(data), standard=_STD)


def test_kernel_frame_model_empty_bank1():
    # Every bank-1 tile fully masked: the reference falls back to 0 and the
    # bank-2 window alone produces the softmax (the guard the fixed-reference
    # frame needs; a naive m0 reference would overflow to inf here).
    data = generate_dual_bank_data(
        q_lens=[2, 1],
        kv_lens=[10, 7],
        heads=4,
        d=32,
        dr=16,
        topk=8,
        window=4,
        page_size=2,
    )
    data["topk_indices"] = torch.full_like(data["topk_indices"], -1)
    assert_accuracy(_kernel_frame_model(data, 4), _call_public(data), standard=_STD)


def test_kernel_frame_model_padding_rows():
    # The model replicates the kernel's forced-fully-masked bias for padding
    # rows; both must agree with the reference on a padded batch.
    data = generate_dual_bank_data(
        q_lens=[2, 1],
        kv_lens=[10, 7],
        heads=4,
        d=32,
        dr=16,
        topk=8,
        window=4,
        page_size=2,
        pad_rows=2,
    )
    assert_accuracy(_kernel_frame_model(data, 4), _call_public(data), standard=_STD)


def test_kernel_frame_model_large_logits_empty_bank1():
    # Overflow stress: bank 1 fully masked AND window logits beyond exp()
    # range. A zero reference would compute exp(logit) = inf -> NaN; the
    # first-non-empty-tile reference keeps the frame exact. The reference
    # max asserts the fixture really exceeds the fp32 exp range (~88).
    data = generate_dual_bank_data(
        q_lens=[1],
        kv_lens=[200],
        heads=4,
        d=512,
        dr=64,
        topk=8,
        window=4,
        page_size=4,
    )
    data["topk_indices"] = torch.full_like(data["topk_indices"], -1)
    data["query"] = (data["query"].float() * 60).to(data["query"].dtype)
    assert _call_public(data)[1].max().item() > 88
    assert_accuracy(_kernel_frame_model(data, 4), _call_public(data), standard=_STD)


def test_kernel_frame_model_large_logits_scattered_padding():
    # Tile 0 fully masked while later bank-1 tiles hold valid candidates
    # (scattered -1 padding, not left-aligned): the reference must come from
    # the first non-empty tile, not from a degenerate 0.
    data = generate_dual_bank_data(
        q_lens=[1],
        kv_lens=[600],
        heads=4,
        d=512,
        dr=64,
        topk=16,
        window=4,
        page_size=4,
    )
    data["topk_indices"][:, :, :8] = -1  # valid entries start in tile 1
    data["query"] = (data["query"].float() * 60).to(data["query"].dtype)
    assert _call_public(data)[1].max().item() > 88
    assert_accuracy(_kernel_frame_model(data, 8), _call_public(data), standard=_STD)


# ---------------------------------------------------------------------------
# Fused CCE kernel on NPU (arch35): public-interface accuracy/performance.
# ---------------------------------------------------------------------------

CCE_DIMS = dict(heads=64, d=512, dr=64, topk=2048, window=128)

# Device tolerances against torch_native on the same inputs. The kernel's
# vector-unit exp is fp32, the P cast to bf16 bounds the numerator error at
# 2**-9 and the final bf16 store costs another 2**-9, i.e. <=0.6% worst case;
# 2e-2 keeps a 3x margin. The fp32 entries cover max/sum, where only the dot
# summation order separates the two sides for max (guarded tighter below) and
# the vector exp/complement frame adds its own rounding for sum.
_STD_NPU = {
    "torch.float32": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2),
}
# max is a plain fp32 maximum over fp32 dot products: no exp, no bf16 cast, so
# only the summation order of the dot differs. Guard it 5x tighter than sum.
_STD_MAX_TIGHT = {"torch.float32": AccuracyStandard(atol=2e-4, rtol=2e-4)}
# The two-pass pipeline adds sparse_flash_attention's bf16 output and the
# npu_attention_update LSE merge on top, so the pipeline comparisons keep the
# shared 5e-2 instead of the kernel-vs-reference bound.
_STD_PIPELINE = {
    "torch.float32": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=5e-2),
}


def _npu_available():
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        return torch.npu.is_available()
    except Exception:
        return False


requires_npu = pytest.mark.skipif(
    not _npu_available(), reason="requires an Ascend NPU (arch35)"
)

# Device shapes/distributions shared by the accuracy cases and the strided-pool
# bitwise sweep. KV lengths cross every page and tile edge (a single key, the
# last partial page, one key past a page, eight requests); page sizes 1/64/128
# cover the block-table arithmetic; profiles cover activation outliers and
# logits near the kernel's documented exp envelope; index_span leaves 98% of
# the top-k row masked.
_CCE_CFGS = [
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS),
        id="production",
    ),
    pytest.param(
        dict(q_lens=[1, 1, 1], kv_lens=[2048, 128, 1], page_size=128, **CCE_DIMS),
        id="kv-shorter-than-topk",
    ),
    pytest.param(
        dict(q_lens=[4, 2], kv_lens=[300, 129], page_size=64, **CCE_DIMS),
        id="page-64",
    ),
    pytest.param(
        dict(q_lens=[3], kv_lens=[3], page_size=128, **CCE_DIMS),
        id="window-crosses-start",
    ),
    pytest.param(
        dict(
            q_lens=[2, 2],
            kv_lens=[500, 400],
            page_size=128,
            mask_all_rows=(1, 2),
            **CCE_DIMS,
        ),
        id="masked-rows",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            pad_rows=2,
            **CCE_DIMS,
        ),
        id="padded-batch",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        ),
        id="separate-block-tables",
    ),
    pytest.param(
        dict(
            q_lens=[1] * 8,
            kv_lens=[4096, 3000, 2049, 1025, 300, 129, 128, 1],
            page_size=128,
            **CCE_DIMS,
        ),
        id="batch-8-mixed-shapes",
    ),
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[70, 33], page_size=1, **CCE_DIMS),
        id="page-1",
    ),
    pytest.param(
        dict(q_lens=[2, 2], kv_lens=[8193, 4097], page_size=128, **CCE_DIMS),
        id="kv-tail-page",
    ),
    pytest.param(
        dict(q_lens=[16], kv_lens=[6000], page_size=128, **CCE_DIMS),
        id="prefill-16-rows",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            seed=1,
            profile="outlier",
            **CCE_DIMS,
        ),
        id="outlier-values",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            seed=2,
            profile="large",
            **CCE_DIMS,
        ),
        id="large-logits",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            index_span=0.02,
            **CCE_DIMS,
        ),
        id="sparse-topk-span",
    ),
]


def _to_npu(data):
    return {k: (v.npu() if isinstance(v, torch.Tensor) else v) for k, v in data.items()}


@requires_npu
@pytest.mark.parametrize("cfg", _CCE_CFGS)
def test_cce_matches_torch_native(cfg):
    """Fused CCE kernel vs the torch_native reference across shapes and
    input distributions."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(generate_dual_bank_data(**cfg))
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


@requires_npu
def test_cce_split_k_matches_torch_native():
    """Split-K is opt-in for bf16 too (the merge kernel is dtype-agnostic).

    Kept separate from ``test_cce_matches_torch_native`` so the default
    single-pass path stays exactly the pre-split launch.
    """
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS
        )
    )
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs={**data, "enable_split_k": True},
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


@requires_npu
def test_cce_empty_bank1():
    """All -1 top-k: the kernel's guarded reference must not overflow."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[300, 200], page_size=128, **CCE_DIMS
        )
    )
    data["topk_indices"] = torch.full_like(data["topk_indices"], -1)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


@requires_npu
def test_cce_large_logits_empty_bank1():
    """Empty bank 1 with window logits beyond the fp32 exp range: the
    first-non-empty-tile reference must keep exp() finite (a zero reference
    would overflow to inf and produce NaN)."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(q_lens=[1], kv_lens=[2000], page_size=128, **CCE_DIMS)
    )
    data["topk_indices"] = torch.full_like(data["topk_indices"], -1)
    data["query"] = (data["query"].float() * 60).to(data["query"].dtype)
    assert data["query"].float().abs().max().item() > 100  # fixture sanity
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


@requires_npu
def test_cce_empty_bank2_degenerates():
    """All -1 window: bank 2 contributes nothing; result is bank-1 only."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 2], kv_lens=[500, 400], page_size=128, **CCE_DIMS
        )
    )
    data["window_indices"] = torch.full_like(data["window_indices"], -1)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


@requires_npu
@pytest.mark.extra_checks
def test_cce_1m_kv():
    """GLM-5.4 ceiling: one request with a 1M-token KV (8192 pages)."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[1], kv_lens=[1048576], page_size=128, **CCE_DIMS
        )
    )
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


@requires_npu
def test_cce_rejections():
    """Variant limits raise before launch; T=0 returns empty tensors."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    def call(data):
        return looplm_dual_bank_sparse_attention(
            data["query"],
            data["query_rope"],
            data["prefix_kv"],
            data["prefix_kr"],
            data["current_kv"],
            data["current_kr"],
            data["topk_indices"],
            data["window_indices"],
            data["block_table"],
            data["actual_seq_qlen"],
            data["actual_seq_lengths_kv"],
            data["scale"],
            impl="cce",
        )

    base = generate_dual_bank_data(q_lens=[1], kv_lens=[300], page_size=128, **CCE_DIMS)
    with pytest.raises(ValueError, match="64 heads"):
        call(
            generate_dual_bank_data(
                q_lens=[1], kv_lens=[300], page_size=128, **{**CCE_DIMS, "heads": 32}
            )
        )
    with pytest.raises(ValueError, match="top-2048"):
        call(
            generate_dual_bank_data(
                q_lens=[1], kv_lens=[300], page_size=128, **{**CCE_DIMS, "topk": 1024}
            )
        )
    with pytest.raises(ValueError, match="128-wide"):
        call(
            generate_dual_bank_data(
                q_lens=[1], kv_lens=[300], page_size=128, **{**CCE_DIMS, "window": 64}
            )
        )
    with pytest.raises(ValueError, match="bf16"):
        call({**base, "query": base["query"].half()})
    out, m, s = call(generate_dual_bank_data(q_lens=[0], kv_lens=[8], **CCE_DIMS))
    assert out.shape[0] == 0 and m.shape[1] == 0 and s.shape[1] == 0


@requires_npu
def test_cce_performance():
    """Decode-shaped baseline: profiles both the CCE kernel and the
    torch_native combination on the same inputs (one CSV row per impl)."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[1, 1, 1, 1],
            kv_lens=[8192, 4096, 2048, 1024],
            page_size=128,
            **CCE_DIMS,
        )
    )
    for impl, impl_ref in (("cce", "torch_native"), ("torch_native", "cce")):
        executor = check_accuracy(
            looplm_dual_bank_sparse_attention,
            kwargs=data,
            impl=impl,
            impl_ref=impl_ref,
            standard=_STD_NPU,
        )
        check_performance(executor, enable_perf=True)


# ---------------------------------------------------------------------------
# Strided KV pools. SGLang hands the operator views, not dense tensors: its MLA
# pool keeps one packed row per token and layer (512 latent + 64 rope), and a
# token-major pool puts all of a token's layers next to each other, so the
# distance between adjacent tokens is a property of the pool, not of the row.
# ---------------------------------------------------------------------------


def _pack_pools(
    data, *, prefix_layers=1, current_layers=1, prefix_slot=0, current_slot=0, row_pad=0
):
    """Re-host the four dense pools of ``data`` in packed token-major storage.

    Each bank gets its own storage ``[rows, layers, 512 + 64 + row_pad]``: one
    token's ``layers`` rows are adjacent, the bank's data sits in one layer
    slot, and every other element holds unrelated random values. The returned
    views have the operator's ``[P, Bs, 1, 512]`` / ``[P, Bs, 1, 64]`` shape
    with a row pitch of ``layers * row`` (576 for the layer-major pool with one
    layer, a whole entry for a token-major one), so a read through the wrong
    pitch or slot picks up the decoys. Runs on whatever device ``data`` is on.
    """
    packed = dict(data)
    storages = {}
    d, dr = data["prefix_kv"].shape[-1], data["prefix_kr"].shape[-1]
    row = d + dr + row_pad
    for bank, layers, slot in (
        ("prefix", prefix_layers, prefix_slot),
        ("current", current_layers, current_slot),
    ):
        dense_kv, dense_kr = data[f"{bank}_kv"], data[f"{bank}_kr"]
        pages, page_size = dense_kv.shape[0], dense_kv.shape[1]
        rows = pages * page_size
        storage = torch.randn(
            rows, layers, row, dtype=dense_kv.dtype, device=dense_kv.device
        )
        storage[:, slot, :d] = dense_kv.reshape(rows, d)
        storage[:, slot, d : d + dr] = dense_kr.reshape(rows, dr)
        # Strides are written out instead of derived through reshape: with
        # page_size=1 the inserted size-1 dimensions make reshape fall back to
        # a contiguous copy, which would silently turn the fixture dense.
        kv = torch.as_strided(
            storage,
            (pages, page_size, 1, d),
            (page_size * layers * row, layers * row, layers * row, 1),
            slot * row,
        )
        kr = torch.as_strided(
            storage,
            (pages, page_size, 1, dr),
            (page_size * layers * row, layers * row, layers * row, 1),
            slot * row + d,
        )
        assert kv.stride(3) == 1 and kv.stride(1) == layers * row
        assert kv.stride(0) == page_size * kv.stride(1)
        assert not kv.is_contiguous() and not kr.is_contiguous()
        packed[f"{bank}_kv"], packed[f"{bank}_kr"] = kv, kr
        storages[bank] = storage
    return packed, storages


def _call_cce(data, **kwargs):
    """``impl="cce"`` whatever the host arch resolves ``auto`` to."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    return _call_public(data, impl="cce", **kwargs)


def _check_cce_accuracy(data):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )


def _assert_same(triples, other):
    for a, b in zip(triples, other):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "layers",
    [
        pytest.param(dict(prefix_layers=1, current_layers=1), id="layer-major-576"),
        pytest.param(
            dict(prefix_layers=3, current_layers=1, prefix_slot=2),
            id="token-major-1728",
        ),
        pytest.param(
            dict(prefix_layers=3, current_layers=5, prefix_slot=1, current_slot=4),
            id="both-token-major",
        ),
    ],
)
def test_torch_native_packed_pool_views_match_dense(layers):
    """The packed views hold exactly the dense pools' data (fixture contract):
    the reference, which indexes rows logically, cannot tell them apart."""
    dense = generate_dual_bank_data(
        q_lens=[2, 1], kv_lens=[300, 200], page_size=128, **CCE_DIMS
    )
    packed, _ = _pack_pools(dense, **layers)
    prefix_layers = layers["prefix_layers"]
    current_layers = layers["current_layers"]
    prefix_slot = layers.get("prefix_slot", 0)
    current_slot = layers.get("current_slot", 0)
    assert packed["prefix_kv"].stride(1) == 576 * prefix_layers
    assert packed["current_kr"].stride(1) == 576 * current_layers
    # The rope view starts after the 512-wide latent of the same layer slot.
    assert packed["prefix_kr"].storage_offset() == prefix_slot * 576 + 512
    assert packed["current_kr"].storage_offset() == current_slot * 576 + 512
    _assert_same(_call_public(dense), _call_public(packed))


@requires_npu
@pytest.mark.parametrize(
    "layers",
    [
        pytest.param(dict(prefix_layers=1, current_layers=1), id="layer-major-576"),
        pytest.param(
            dict(prefix_layers=3, current_layers=1, prefix_slot=2),
            id="token-major-1728",
        ),
        pytest.param(
            dict(prefix_layers=3, current_layers=5, prefix_slot=1, current_slot=4),
            id="both-token-major",
        ),
    ],
)
def test_cce_packed_pool_views(layers):
    """A strided pool reads exactly what its contiguous copy reads.

    Bit-for-bit against the same kernel on the dense pools (identical inputs,
    identical instruction stream), then against torch_native on the views.
    Separate page tables put each bank in its own pool with its own pitch.
    """
    dense = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        )
    )
    packed, _ = _pack_pools(dense, **layers)
    _assert_same(_call_cce(dense), _call_cce(packed))
    _check_cce_accuracy(packed)


@requires_npu
def test_cce_packed_pool_graph_replay():
    """What the sglang decode graph relies on. Captured once on strided pool
    views, the replay must read the CURRENT pool, index and page-table
    contents, i.e. the baked pitch addresses live memory and nothing is
    cached from capture time."""
    import torch_npu  # noqa: F401

    dense = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        )
    )
    packed, storages = _pack_pools(dense, prefix_layers=3, current_layers=2)
    for _ in range(2):  # warmup, as the graph runner does
        _call_cce(packed)
    torch.npu.synchronize()
    side = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=side, auto_dispatch_capture=True):
        captured = _call_cce(packed)

    graph.replay()
    torch.npu.synchronize()
    _assert_same(captured, _call_cce(packed))
    before = [t.clone() for t in captured]

    # Rewrite every input the kernel dereferences, in place.
    for storage in storages.values():
        storage.copy_(torch.randn_like(storage))
    shuffled = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            seed=7,
            **CCE_DIMS,
        )
    )
    for key in ("topk_indices", "window_indices", "block_table", "current_block_table"):
        packed[key].copy_(shuffled[key])

    graph.replay()
    torch.npu.synchronize()
    _assert_same(captured, _call_cce(packed))
    assert not torch.equal(captured[0], before[0])  # the rewrite was visible
    _check_cce_accuracy(packed)


@requires_npu
def test_cce_pool_pitch_rejections():
    """A pool must be describable by ONE row pitch; anything else is rejected
    before launch rather than silently copied or mis-addressed."""
    base = _to_npu(
        generate_dual_bank_data(q_lens=[1], kv_lens=[300], page_size=128, **CCE_DIMS)
    )
    assert len(_call_cce(base)) == 3  # dense pools: pitch == width, accepted

    kv = _pack_pools(base)[0]["prefix_kv"]
    size, stride = kv.shape, kv.stride()
    uneven = torch.as_strided(
        kv, size, (stride[0] - stride[1], stride[1], stride[2], stride[3])
    )
    with pytest.raises(RuntimeError, match="evenly pitched pages"):
        _call_cce({**base, "prefix_kv": uneven})
    # Every other element of a wider row: needs a backing row that fits it.
    roomy = _pack_pools(base, row_pad=512)[0]["prefix_kv"]
    gapped = torch.as_strided(roomy, size, (*roomy.stride()[:3], 2))
    with pytest.raises(RuntimeError, match="stride\\[3\\]==1"):
        _call_cce({**base, "prefix_kv": gapped})
    # 512 + 64 + 8: the pitch is no 32B multiple, so row bases lose alignment.
    misaligned = _pack_pools(base, row_pad=8)[0]
    assert misaligned["prefix_kv"].stride(1) == 584
    with pytest.raises(RuntimeError, match="multiple of 16 elements"):
        _call_cce(misaligned)


@requires_npu
def test_cce_return_stats_bitwise():
    """``out`` does not depend on the statistics fold: the out-only launch
    (null max/sum) is bit-identical to the 3-output launch, on strided pools
    as well as dense ones."""
    dense = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            pad_rows=2,
            **CCE_DIMS,
        )
    )
    packed, _ = _pack_pools(dense, prefix_layers=3, current_layers=1)
    for name, data in (("dense", dense), ("strided", packed)):
        out, _, _ = _call_cce(data)
        only = _call_cce(data, return_stats=False)
        assert isinstance(only, torch.Tensor), name
        assert torch.equal(only, out), name
        assert float(only[3:].float().abs().max()) == 0.0, name  # padding rows


@requires_npu
def test_cce_cumulative_ends_empty_request():
    """Cumulative ends with a flat tail (a request owning no rows, the padded
    decode batch) and with row ends that differ from raw lengths."""
    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[1, 2, 0, 0],
            kv_lens=[3000, 2600, 128, 1],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        )
    )
    assert data["actual_seq_qlen"].tolist() == [1, 3, 3, 3]
    _check_cce_accuracy(data)


@requires_npu
def test_cce_single_valid_key_is_bit_exact():
    """One candidate in the union: softmax is exactly 1, so ``out`` must be
    the pooled V row bit for bit and ``sum`` exactly 1.0, with no tolerance
    involved. A wrong page table, slot or row pitch reads a decoy row."""
    data = generate_dual_bank_data(q_lens=[1], kv_lens=[1], page_size=1, **CCE_DIMS)
    # An all -1 window leaves the single top-k entry as the only candidate.
    data["window_indices"] = torch.full_like(data["window_indices"], -1)
    data = _to_npu(data)
    out, _, total = _call_cce(data)
    slot = int(data["block_table"][0, 0])
    expected = data["prefix_kv"].reshape(-1, CCE_DIMS["d"])[slot]
    assert torch.equal(out[0], expected.reshape(1, -1).expand_as(out[0]))
    assert torch.equal(total, torch.ones_like(total))


@requires_npu
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128),
            id="production",
        ),
        pytest.param(
            dict(q_lens=[1], kv_lens=[8193], page_size=128, seed=1, profile="outlier"),
            id="outlier-kv-tail",
        ),
    ],
)
def test_cce_softmax_max_is_tight(cfg):
    """``max`` is an fp32 maximum over fp32 dot products: no exp and no bf16
    cast, so only the dot summation order can differ from the reference. It
    is guarded 5x tighter than ``sum``; a row reading wrong K picks up a
    different maximum instead of hiding inside the output tolerance."""
    data = _to_npu(generate_dual_bank_data(**cfg, **CCE_DIMS))
    got = _call_cce(data)
    ref = _call_public(data, impl="torch_native")
    assert_accuracy(got[1], ref[1], standard=_STD_MAX_TIGHT, path="max")


def _batch_of_singles(requests, *, page_size=128, **dims):
    """Concatenate independent single-request fixtures into one batch.

    Each request comes from its own generator call with its own seed, so its
    queries, pools, indices and page table do not depend on which other
    requests share the batch. Page-table ids are shifted onto the request's
    slice of the concatenated pools.
    """
    parts = [
        generate_dual_bank_data(
            q_lens=[req["q_len"]],
            kv_lens=[req["kv_len"]],
            page_size=page_size,
            seed=req["seed"],
            profile=req.get("profile", "normal"),
            index_span=req.get("index_span"),
            separate_current_table=True,
            **dims,
        )
        for req in requests
    ]
    merged = {
        key: torch.cat([part[key] for part in parts])
        for key in ("query", "query_rope", "topk_indices", "window_indices")
    }
    for bank in ("prefix", "current"):
        for suffix in ("kv", "kr"):
            merged[f"{bank}_{suffix}"] = torch.cat(
                [part[f"{bank}_{suffix}"] for part in parts], dim=0
            )
    page_offsets = [0]
    for part in parts:
        page_offsets.append(page_offsets[-1] + part["prefix_kv"].shape[0])
    width = max(part["block_table"].shape[1] for part in parts)
    for key in ("block_table", "current_block_table"):
        table = torch.zeros(len(parts), width, dtype=torch.int32)
        for i, (part, offset) in enumerate(zip(parts, page_offsets)):
            source = part[key][0]
            table[i, : source.numel()] = source + offset
        merged[key] = table
    merged["actual_seq_qlen"] = (
        torch.tensor([req["q_len"] for req in requests], dtype=torch.int32)
        .cumsum(0)
        .to(torch.int32)
    )
    merged["actual_seq_lengths_kv"] = torch.tensor(
        [req["kv_len"] for req in requests], dtype=torch.int32
    )
    merged["scale"] = parts[0]["scale"]
    return merged


@requires_npu
def test_cce_rows_do_not_depend_on_batch_composition():
    """Cumulative-ends ownership, checked bit for bit: a request's rows are
    identical whether it runs alone, first or last in a batch. An off-by-one
    window over ``actual_seq_qlen`` puts rows on the neighbouring request's
    page table, which changes them."""
    first = dict(q_len=2, kv_len=500, seed=11)
    second = dict(q_len=3, kv_len=300, seed=12)
    alone = _to_npu(_batch_of_singles([first], **CCE_DIMS))
    both = _to_npu(_batch_of_singles([first, second], **CCE_DIMS))
    swapped = _to_npu(_batch_of_singles([second, first], **CCE_DIMS))
    out_alone, max_alone, sum_alone = _call_cce(alone)
    out_both, max_both, sum_both = _call_cce(both)
    out_swapped, max_swapped, sum_swapped = _call_cce(swapped)
    assert torch.equal(out_alone, out_both[:2])
    assert torch.equal(out_alone, out_swapped[3:])
    assert torch.equal(max_alone, max_both[:, :2])
    assert torch.equal(max_alone, max_swapped[:, 3:])
    assert torch.equal(sum_alone, sum_both[:, :2])
    assert torch.equal(sum_alone, sum_swapped[:, 3:])
    _check_cce_accuracy(both)


@requires_npu
@pytest.mark.parametrize("cfg", _CCE_CFGS)
def test_cce_strided_pool_is_bit_identical(cfg):
    """Every shape and distribution: packed (non-contiguous) pools produce
    bit-identical out/max/sum to their dense twins, with and without the
    statistics fold. This is the tolerance-free guard for the row-pitch
    addressing change."""
    dense = _to_npu(generate_dual_bank_data(**cfg))
    packed, _ = _pack_pools(
        dense, prefix_layers=3, current_layers=2, prefix_slot=1, current_slot=1
    )
    _assert_same(_call_cce(dense), _call_cce(packed))
    assert torch.equal(
        _call_cce(dense, return_stats=False), _call_cce(packed, return_stats=False)
    )


def _permute_pages(data, seed):
    """Relabel every pool page and rewrite both page tables to match.

    ``new_pool[k] = old_pool[perm[k]]`` and ``new_table[b, j] = inverse[
    old_table[b, j]]`` keep the logical KV identical, so the operator must
    produce bit-identical outputs; any page-arithmetic error picks up other
    rows. Everything stays on the input device: the test conftest sets a
    default device, so ``.cpu()`` is not a reliable escape hatch.
    """
    out = dict(data)
    torch.manual_seed(seed)
    for bank, table_key in (
        ("prefix", "block_table"),
        ("current", "current_block_table"),
    ):
        pool_kv, pool_kr = data[f"{bank}_kv"], data[f"{bank}_kr"]
        pages, device = pool_kv.shape[0], pool_kv.device
        perm = torch.randperm(pages, device=device)
        inverse = torch.empty(pages, dtype=torch.long, device=device)
        inverse.scatter_(0, perm, torch.arange(pages, dtype=torch.long, device=device))
        out[f"{bank}_kv"] = torch.index_select(pool_kv, 0, perm)
        out[f"{bank}_kr"] = torch.index_select(pool_kr, 0, perm)
        table = data[table_key].long()
        out[table_key] = (
            torch.index_select(inverse, 0, table.reshape(-1))
            .reshape(table.shape)
            .to(data[table_key].dtype)
        )
    return out


@requires_npu
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128),
            id="production",
        ),
        pytest.param(
            dict(q_lens=[1] * 4, kv_lens=[2049, 1025, 129, 1], page_size=128),
            id="mixed-shapes",
        ),
        pytest.param(
            dict(q_lens=[2, 1], kv_lens=[70, 33], page_size=1),
            id="page-1",
        ),
    ],
)
def test_cce_page_relabel_is_bit_identical(cfg):
    """Page ids are arbitrary: permuting the pools and rewriting both page
    tables must leave out/max/sum bit-identical. Catches wrong page strides,
    wrong page_size arithmetic and a bank reading the other bank's table."""
    data = _to_npu(
        generate_dual_bank_data(separate_current_table=True, **cfg, **CCE_DIMS)
    )
    relabeled = _permute_pages(data, seed=99)
    _assert_same(_call_cce(data), _call_cce(relabeled))
    assert torch.equal(
        _call_cce(data, return_stats=False),
        _call_cce(relabeled, return_stats=False),
    )


# ---------------------------------------------------------------------------
# Two-pass production pipeline vs the fused operator.
#
# sglang's forward_dual_bank_npu is not a registered operator: it runs two
# Ascend sparse_flash_attention calls (prefix bank at the Top-K indices,
# current bank at the causal window) and merges them with
# npu_attention_update. The helpers below replicate that flow verbatim so the
# fused operator (cce and torch_native) is validated against the production
# pipeline it replaces. torch_native vs cce is covered above.
# ---------------------------------------------------------------------------

_SPARSE_INDEX_ALIGN = 128  # sglang ascend backend sparse-index row alignment


def _build_window_indices_two_pass(positions, window, num_rows):
    """sglang build_window_indices replica: TRAILING -1 sentinels.

    The Ascend sparse kernel skips a trailing -1 run but treats a -1 that
    follows a valid index as a terminator, so the two-pass flow cannot reuse
    the fused op's leading--1 window layout (build_loop_window_indices).
    """
    pos = positions.reshape(-1)
    if pos.numel() < num_rows:
        pos = torch.nn.functional.pad(pos, (0, num_rows - pos.numel()))
    else:
        pos = pos[:num_rows]
    valid_len = torch.clamp(pos + 1, max=window)
    start = pos - valid_len + 1
    offsets = torch.arange(window, dtype=pos.dtype, device=pos.device)
    logical = start.reshape(-1, 1) + offsets.reshape(1, -1)
    valid = offsets.reshape(1, -1) < valid_len.reshape(-1, 1)
    return torch.where(valid, logical, torch.full_like(logical, -1)).to(torch.int32)


def test_two_pass_window_indices_trailing_sentinel():
    got = _build_window_indices_two_pass(torch.tensor([0, 1, 5]), 4, 4)
    assert got.tolist() == [
        [0, -1, -1, -1],  # window clipped at the sequence start
        [0, 1, -1, -1],
        [2, 3, 4, 5],
        [0, -1, -1, -1],  # padding row reads position 0
    ]
    # The fused op's layout is the mirror image: leading -1s.
    assert build_loop_window_indices(torch.tensor([0, 1, 5]), 4)[:, 0].tolist() == [
        [-1, -1, -1, 0],
        [-1, -1, 0, 1],
        [2, 3, 4, 5],
    ]


def _lse_from_kernel(softmax_max, softmax_sum, rows):
    """sglang _lse_from_kernel replica: natural-log LSE [rows, heads].

    The Ascend kernel returns max/sum as [H, T, 1]; permute to token-major.
    """
    lse = softmax_max.float() + torch.log(softmax_sum.float())
    heads = lse.numel() // rows if rows else 0
    if lse.dim() == 3:
        lse = lse.permute(1, 0, 2).reshape(rows, heads)
    else:
        lse = lse.reshape(rows, heads)
    return lse


def _sparse_bank_with_lse(
    *,
    q_nope,
    q_pe,
    kv,
    kr,
    sparse_indices,
    block_table,
    scale,
    actual_seq_qlen,
    actual_seq_lengths_kv,
):
    """One bank of the two-pass flow: sglang _sparse_with_lse replica.

    ``actual_seq_qlen`` must be CUMULATIVE query lengths (the Ascend kernel
    reads its last element as the total row count); ``actual_seq_lengths_kv``
    stays raw per-request lengths. See sglang ascend_backend: cumsum for
    prefill, arange(1, T+1) for decode.
    """
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    out, softmax_max, softmax_sum = sparse_flash_attention(
        query=q_nope,
        key=kv,
        value=kv,
        query_rope=q_pe,
        key_rope=kr,
        sparse_indices=sparse_indices,
        scale_value=scale,
        actual_seq_lengths_query=actual_seq_qlen.to(dtype=torch.int32),
        actual_seq_lengths_kv=actual_seq_lengths_kv.to(dtype=torch.int32),
        block_table=block_table,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        # The indices already encode causal visibility (Top-K / window), so no
        # extra causal mask; the DCP sparse path uses the same mode.
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=True,
    )
    return out, _lse_from_kernel(softmax_max, softmax_sum, out.shape[0])


def _merge_banks_two_pass(out_a, lse_a, out_b, lse_b):
    """sglang _merge_banks replica: one softmax over both banks' real heads."""
    import torch_npu

    rows, heads, dim = out_a.shape
    merged, _ = torch_npu.npu_attention_update(
        (lse_a.reshape(-1), lse_b.reshape(-1)),
        (
            out_a.float().reshape(-1, dim),
            out_b.float().reshape(-1, dim),
        ),
        0,
    )
    return merged.to(out_a.dtype).reshape(rows, heads, dim)


def _two_pass_dual_bank(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    scale,
    *,
    impl="two_pass",
):
    """sglang forward_dual_bank_npu replica (non-SWA: one shared page table).

    ``window_indices`` only lends its width: the window is rebuilt from the
    request positions with trailing -1 sentinels, which the Ascend kernel
    requires. ``actual_seq_qlen`` is the operator contract's CUMULATIVE query
    lengths -- what sglang hands over natively. ``impl`` is accepted for
    make_executor compatibility and ignored. A fully-masked row (every bank
    entry -1) is outside this flow's contract -- production rows always keep
    their current position -- so comparisons must not use the generator's
    mask_all_rows.
    """
    del impl
    tokens, num_heads, latent = query.shape
    if tokens == 0:
        return query.new_empty((0, num_heads, latent))
    device = query.device
    window = window_indices.shape[-1]
    ends = [int(e) for e in actual_seq_qlen.tolist()]
    q_lens = [end - start for start, end in zip([0] + ends[:-1], ends)]
    kv_lens = [int(k) for k in actual_seq_lengths_kv.tolist()]
    real_rows = ends[-1]
    # Decode-style positions: each request's rows are its last q_len
    # positions; padding rows (past real_rows) read position 0.
    positions = (
        torch.cat(
            [
                torch.arange(kl - ql, kl, device=device)
                for ql, kl in zip(q_lens, kv_lens)
                if ql > 0
            ]
        )
        if real_rows
        else torch.empty(0, dtype=torch.long, device=device)
    )
    valid_rows = torch.arange(tokens, device=device) < real_rows
    # The Ascend kernel takes CUMULATIVE query lengths (their last element is
    # the total row count); the fused operator now consumes the same array.
    q_cumsum = actual_seq_qlen.to(dtype=torch.int32)

    window_idx = _build_window_indices_two_pass(positions, window, tokens)
    if window % _SPARSE_INDEX_ALIGN:
        pad = _SPARSE_INDEX_ALIGN - window % _SPARSE_INDEX_ALIGN
        window_idx = torch.nn.functional.pad(window_idx, (0, pad), value=-1)
    window_idx = torch.where(
        valid_rows.reshape(-1, 1), window_idx, torch.zeros_like(window_idx)
    ).unsqueeze(1)

    # The Ascend sparse kernel needs a power-of-two GQA group.
    pad_heads = 1 << (num_heads - 1).bit_length()
    if pad_heads != num_heads:
        extra = pad_heads - num_heads
        query = torch.cat(
            (query, query[:, -1:, :].expand(-1, extra, -1)), dim=1
        ).contiguous()
        query_rope = torch.cat(
            (query_rope, query_rope[:, -1:, :].expand(-1, extra, -1)), dim=1
        ).contiguous()

    prefix_out, prefix_lse = _sparse_bank_with_lse(
        q_nope=query,
        q_pe=query_rope,
        kv=prefix_kv,
        kr=prefix_kr,
        sparse_indices=topk_indices,
        block_table=block_table,
        scale=scale,
        actual_seq_qlen=q_cumsum,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
    )
    current_out, current_lse = _sparse_bank_with_lse(
        q_nope=query,
        q_pe=query_rope,
        kv=current_kv,
        kr=current_kr,
        sparse_indices=window_idx,
        block_table=block_table,
        scale=scale,
        actual_seq_qlen=q_cumsum,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
    )
    out = _merge_banks_two_pass(prefix_out, prefix_lse, current_out, current_lse)
    if pad_heads != num_heads:
        out = out[:, :num_heads]
    if real_rows < tokens:
        out = torch.where(valid_rows.reshape(-1, 1, 1), out, 0)
    return out


# Shared two-pass comparison configs. mask_all_rows is deliberately absent:
# a row with every bank entry -1 is undefined for the two-pass merge
# (npu_attention_update over two -inf LSEs), while the fused operator
# specifies out=0/max=-inf/sum=0 there.
_TWO_PASS_CFGS = [
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS),
        id="production",
    ),
    pytest.param(
        dict(q_lens=[1, 1, 1], kv_lens=[2048, 128, 1], page_size=128, **CCE_DIMS),
        id="kv-shorter-than-topk",
    ),
    pytest.param(
        dict(q_lens=[4, 2], kv_lens=[300, 129], page_size=64, **CCE_DIMS),
        id="page-64",
    ),
    pytest.param(
        dict(q_lens=[3], kv_lens=[3], page_size=128, **CCE_DIMS),
        id="window-crosses-start",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            pad_rows=2,
            **CCE_DIMS,
        ),
        id="padded-batch",
    ),
    pytest.param(
        dict(
            q_lens=[1, 2, 1, 3],
            kv_lens=[2049, 1025, 129, 4096],
            page_size=128,
            **CCE_DIMS,
        ),
        id="batch-4-mixed-shapes",
    ),
    pytest.param(
        dict(
            q_lens=[1, 1, 1],
            kv_lens=[3000, 2600, 2200],
            page_size=128,
            seed=5,
            profile="outlier",
            **CCE_DIMS,
        ),
        id="outlier-values",
    ),
]


@requires_npu
@pytest.mark.parametrize("cfg", _TWO_PASS_CFGS)
def test_torch_native_matches_two_pass(cfg):
    """torch_native reference vs the two-pass production pipeline."""
    data = _to_npu(generate_dual_bank_data(**cfg))
    ref = _two_pass_dual_bank(**data)
    out, _, _ = _call_public(data, impl="torch_native")
    assert_accuracy(out, ref, standard=_STD_PIPELINE, path="out")


@requires_npu
@pytest.mark.parametrize("cfg", _TWO_PASS_CFGS)
def test_cce_matches_two_pass(cfg):
    """Fused CCE kernel vs the two-pass production pipeline."""
    data = _to_npu(generate_dual_bank_data(**cfg))
    ref = _two_pass_dual_bank(**data)
    out, _, _ = _call_public(data, impl="cce")
    assert_accuracy(out, ref, standard=_STD_PIPELINE, path="out")


@requires_npu
def test_two_pass_matches_naive():
    """The two-pass replica vs the independent naive oracle (small dims).

    The oracle shares no code with the fused operator or the Ascend kernel,
    so this pins the replica itself: it must reproduce the same union
    softmax, proving the replica is a faithful reference rather than a
    rubber stamp for the fused operator.
    """
    data = generate_dual_bank_data(
        q_lens=[2, 1],
        kv_lens=[9, 13],
        heads=8,
        d=512,
        dr=64,
        topk=128,
        window=128,
        page_size=128,
    )
    ref = _naive_dual(data)  # independent oracle; lands on the default device
    out = _two_pass_dual_bank(**_to_npu(data))
    assert_accuracy(out, ref[0], standard=_STD_PIPELINE, path="out")


def _profile_pipeline(request, executor, *, operator_label):
    """check_performance for a non-registered pipeline callable.

    The two-pass flow is not in the operator registry, so get_op_name cannot
    label it; this mirrors check_performance's profiling layout and CSV schema
    with an explicit operator name.
    """
    cli_enable = request.config.getoption("enable_perf")
    if not (cli_enable if cli_enable is not None else True):
        return None
    prof_dir = request.config.getoption("prof_dir")
    csv_path = request.config.getoption("csv_path")
    parameters = getattr(getattr(request.node, "callspec", None), "params", {})
    root = (
        Path.cwd() / "profilings"
        if prof_dir is None
        else Path(prof_dir).expanduser().resolve()
    )
    run_id = profile_case_name(parameters, executor.impl)
    profiling_dir = root / f"prof_{executor.func.__name__}" / run_id
    print(f"Profiling output: {profiling_dir}")
    average_us = benchmark_npu(executor, profiling_dir)
    result = {
        "test_case": request.node.nodeid,
        "operator": operator_label,
        "impl": executor.impl,
        "impl_ref": executor.impl_ref,
        "accuracy_checked": executor.accuracy_checked is True,
        "parameters": json.dumps(parameters, default=str, sort_keys=True),
        "profiling_dir": str(profiling_dir),
        "average_device_task_us": average_us,
        "device": str(torch.device("npu", torch.npu.current_device())),
        "device_name": torch.npu.get_device_name(),
        "warmup": 5,
        "active": 5,
    }
    if csv_path is not None:
        write_result(csv_path, **result)
    print(f"{request.node.nodeid} [{executor.impl}]: {average_us:.3f} us")
    return result


@requires_npu
def test_cce_vs_two_pass_performance(request):
    """Decode-shaped baseline: fused CCE kernel vs the two-pass production
    pipeline on the same inputs (one CSV row per side)."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = _to_npu(
        generate_dual_bank_data(
            q_lens=[1, 1, 1, 1],
            kv_lens=[8192, 4096, 2048, 1024],
            page_size=128,
            **CCE_DIMS,
        )
    )
    executor = check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_NPU,
    )
    # Gate the benchmark on the production-pipeline comparison as well.
    two_pass_checked = not get_skip_acc_check()
    if two_pass_checked:
        assert_accuracy(
            executor()[0],
            _two_pass_dual_bank(**data),
            standard=_STD_PIPELINE,
            path="out",
        )
    two_pass = make_executor(
        _two_pass_dual_bank,
        kwargs=data,
        impl="two_pass",
        impl_ref="cce",
        accuracy_checked=two_pass_checked,
    )
    _profile_pipeline(
        request,
        two_pass,
        operator_label="two_pass.sparse_flash_attention+npu_attention_update",
    )
    check_performance(executor, enable_perf=True)


def test_shared_indexer_indices_deterministic():
    # Indexer-shared scenario: every loop layer of a forward pass reuses the
    # same top-k indices tensor. Indices are pure inputs, so reuse must be
    # bitwise identical to a fresh call with the same values.
    data = generate_dual_bank_data(q_lens=[2, 2], kv_lens=[11, 6], page_size=4)
    first = _call_public(data)
    second = _call_public(data)
    for a, b in zip(first, second):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Performance matrix. Marked extra_checks, so the default run never picks it
# up, and it has no pass/fail assertion: it prints numbers and appends a CSV.
#
#   python -m pytest tests/python/operators/attention/test_looplm_dual_bank_sparse_attention.py \
#     -m extra_checks -k perf_matrix -s \
#     --csv-path build/perf/looplm_perf.csv --prof-dir build/perf/profilings
#
# What makes the numbers usable:
#   * device task time only (NPU profiler, host overhead excluded);
#   * the per-call value is the MEDIAN of the individual launch rows, not
#     sum(captured) / active: a trace that captures 16 launches instead of 10
#     (warmup leaking in) would otherwise read 1.6x slower, and a short kernel
#     captured once reads 11x faster. The captured count is printed per round
#     so that failure mode is visible;
#   * every case is also measured through an NPU graph replay, because that is
#     the production decode path: capture follows SGLang's NPU graph runner
#     (two synchronized warmups, one shared graph_pool_handle, capture on a
#     side stream with auto_dispatch_capture=True), then only replays are
#     timed. LOOPLM_PERF_GRAPH=0 disables it; LOOPLM_PERF_GRAPH_ROUNDS sets its
#     round count (default: same as the eager rounds); LOOPLM_PERF_MODE selects
#     both|eager|graph (graph-only skips eager launches entirely);
#   * LOOPLM_PERF_ONLY accepts comma-separated exact names, globs, or a
#     trailing-dash prefix ("prod-,decode-" selects both families): timing is
#     read from the profiler, so a case filter is also the way to profile just
#     a few of them;
#   * every case sampled in 20 independent rounds (override with
#     LOOPLM_PERF_ROUNDS); the median round is reported AND its profiler
#     directory is the one analysed, so the number and the pipe ratios come
#     from the same execution;
#   * a drift sentinel (same tiny case before and after the matrix) catches a
#     chip that slowed down mid-run, which would otherwise look like a kernel
#     regression on the later cases;
#   * 22 shapes: the production spec from scripts/dsa_dual_bank.py (decode with
#     1 row/request, 64 heads, D=512, rope=64, top-K 2048, window 128, page 128,
#     packMLA 576-wide pool, hybrid-SWA split page tables, prefill rows),
#     a decode batch sweep b1..b128, prefill 16/64/128/512, KV length
#     1/128/64k, page size 1, padding rows, and token-major packed pools;
#   * the same shape list on every build, keyed by the kernel file's SHA-256;
#   * the CSV keeps one row per case and build, and the run prints the delta
#     against the newest row of a DIFFERENT kernel hash, i.e. "better or worse
#     than the last measured build" appears in the same command;
#   * a final PERFORMANCE REPORT: aligned per-case table (median/min/max/cv,
#     us per token and per job, ideal GB/s, TFLOPS, busiest pipe, delta),
#     bottleneck census, decode scaling curve, regression list, noise list,
#     drift verdict, the per-case profiler breakdown of the median round, and
#     a summary CSV next to --csv-path (<name>_summary.csv) with the same
#     columns for spreadsheet use;
#   * ideal KV bytes and MACs derived from the shape, so GB/s and TFLOPS are
#     comparable across cases (they are upper bounds: masked rows read pool
#     row 0, which stays in cache).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[4]
_KERNEL_SOURCE = (
    _REPO_ROOT
    / "csrc/cce/looplm_dual_bank_sparse_attention/op_kernel/looplm_dual_bank_sfa.cce"
)


def _kernel_sha():
    """Short hash of the kernel source: the identity of the measured code."""
    try:
        return hashlib.sha256(_KERNEL_SOURCE.read_bytes()).hexdigest()[:8]
    except OSError:
        return "unknown"


def _git_rev():
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _npu_freq_mhz():
    """Nominal and current NPU frequency, when npu-smi can be queried.

    The repository's tuning notes record a run that dropped to ~100 MHz under
    load while idle looked normal, so the current value during a benchmark is
    part of the evidence: a slow run at low frequency is not a kernel result.
    """
    try:
        import torch_npu  # noqa: F401  (registers torch.npu)

        index = torch.npu.current_device()
    except Exception:
        index = 0
    text = ""
    for cmd in (
        ["npu-smi", "info", "-t", "common", "-i", str(index)],
        ["npu-smi", "info", "-t", "common"],
    ):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            text = out.stdout or ""
        except Exception:
            text = ""
        if "Freq" in text or "freq" in text:
            break
    import re

    def grab(pattern):
        found = re.findall(pattern, text)
        return found[0] if found else "?"

    return grab(r"curFreq\(MHz\)\s*[:|]\s*(\d+)"), grab(
        r"(?<!cur)Freq\(MHz\)\s*[:|]\s*(\d+)"
    )


def _stats(values):
    ordered = sorted(values)
    n = len(ordered)
    mean = sum(ordered) / n
    median = statistics.median(ordered)
    spread = statistics.pstdev(ordered) / mean * 100.0 if n > 1 and mean else 0.0
    return dict(n=n, mean=mean, median=median, lo=ordered[0], hi=ordered[-1], cv=spread)


def _op_rows(directory):
    rows = []
    for path in sorted(Path(directory).rglob("op_summary*.csv")):
        try:
            with path.open(newline="", encoding="utf-8-sig") as stream:
                rows.extend(csv.DictReader(stream))
        except OSError:
            continue
    return rows


def _launch_durations(directory):
    """Per-launch device durations of this operator from the profiler rows.

    ``benchmark_npu`` returns ``sum(all captured launches) / active``. If a
    round's trace captured more (the warmup calls leak in) or fewer (a short
    kernel only lands once) than ``active`` launches, that average is scaled by
    ``captured / active`` -- observed as a 20-round series that jumps between
    1.0x, 1.6x and 11x of the true per-call time. Reading the individual
    launch rows and taking their median is immune to the count; the count is
    returned so a bad capture is visible instead of silently scaling the
    number.
    """
    rows = _op_rows(directory)
    if not rows:
        return []
    duration_col = next(
        (
            name
            for name in rows[0]
            if "duration" in name.lower() and "us" in name.lower()
        ),
        None,
    )
    if duration_col is None:
        duration_col = next((name for name in rows[0] if "time" in name.lower()), None)
    if duration_col is None:
        return []

    def pick(predicate):
        values = []
        for row in rows:
            try:
                value = float(row[duration_col])
            except (KeyError, TypeError, ValueError):
                continue
            if value > 0 and predicate(row):
                values.append(value)
        return values

    named = pick(
        lambda row: "looplm"
        in (str(row.get("Op Name", "")) + str(row.get("OP Type", ""))).lower()
    )
    if named:
        return named
    compute = pick(lambda row: "core" in str(row.get("Task Type", "")).lower())
    return compute or pick(lambda row: True)


def _capture_graph(executor, pool=None, warmup=2):
    """Capture one launch the way SGLang's NPU graph runner does.

    SGLang's ``NPUCudaGraphBackend._capture_one`` runs two warmups with a
    synchronize each (kernels loaded, one-time setup paid), keeps ONE
    ``graph_pool_handle()`` for every captured shape, then captures inside
    ``torch.npu.graph(graph, pool=..., stream=..., auto_dispatch_capture=True)``
    on a side stream. Same recipe here, so a graph replay measures the
    production path rather than a different capture mode.

    Returns ``(graph, captured_output)``. The output must stay alive for as long
    as the graph is replayed: replay reuses the private pool's addresses.
    """
    import torch_npu  # noqa: F401  (registers torch.npu)

    stream = torch.npu.Stream()
    if pool is None:
        pool = torch.npu.graph_pool_handle()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for _ in range(warmup):
            executor()
            torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(
            graph, pool=pool, stream=stream, auto_dispatch_capture=True
        ):
            output = executor()
    torch.npu.synchronize()
    return graph, output


def _pipe_summary(directory):
    """Group the profiler's op rows and keep the per-pipe utilisation ratios."""
    rows = _op_rows(directory)
    if not rows:
        return []
    duration_col = next(
        (
            name
            for name in rows[0]
            if "duration" in name.lower() and "us" in name.lower()
        ),
        None,
    )
    if duration_col is None:
        duration_col = next((name for name in rows[0] if "time" in name.lower()), None)
    if duration_col is None:
        return []
    groups = {}
    for row in rows:
        try:
            duration = float(row[duration_col])
        except (KeyError, TypeError, ValueError):
            continue
        name = row.get("Op Name") or row.get("OP Type") or "?"
        entry = groups.setdefault(name, {"total": 0.0, "n": 0, "ratios": {}})
        entry["total"] += duration
        entry["n"] += 1
        for key, value in row.items():
            # "_ratio", not "ratio": "Duration" contains the latter.
            if "_ratio" not in key.lower():
                continue
            try:
                entry["ratios"].setdefault(key, []).append(float(value))
            except (TypeError, ValueError):
                continue
    summary = []
    for name, entry in groups.items():
        ratios = {
            key: sum(vals) / len(vals) for key, vals in entry["ratios"].items() if vals
        }
        summary.append((name, entry["total"], entry["n"], ratios))
    summary.sort(key=lambda item: -item[1])
    return summary


def _bottleneck(ratios):
    """One-word hint from the busiest pipe ratio, when the profiler has them."""
    if not ratios:
        return "n/a"

    def norm(value):
        return value / 100.0 if value > 1.5 else value

    best = max(ratios.items(), key=lambda kv: norm(kv[1]))
    key, value = best
    share = norm(value)
    lowered = key.lower()
    for token, label in (
        ("mac", "cube"),
        ("cube", "cube"),
        ("fixpipe", "fixpipe"),
        ("mte2", "mte2"),
        ("mte3", "mte3"),
        ("mte1", "mte1"),
        ("vec", "vector"),
        ("scalar", "scalar"),
        ("ub", "ub"),
    ):
        if token in lowered:
            return f"{label} {share * 100:.0f}%"
    return f"{key} {share * 100:.0f}%"


def _format_table(headers, rows, aligns=None):
    """Aligned text table; column width is the widest cell, two spaces between."""
    aligns = aligns or ["<"] * len(headers)
    widths = [len(str(header)) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))

    def render(cells):
        return "  " + "  ".join(
            f"{str(cell):{aligns[index]}{widths[index]}}"
            for index, cell in enumerate(cells)
        )

    lines = [render(headers), "  " + "  ".join("-" * width for width in widths)]
    lines.extend(render(row) for row in rows)
    return lines


def _derived(cfg, tokens, median_us):
    """Ideal traffic and maths for the shape, and the rates they imply."""
    topk, window, heads = cfg["topk"], cfg["window"], cfg["heads"]
    jobs = tokens * heads // 64
    candidates = topk + window
    kv_bytes = jobs * candidates * (512 + 64) * 2
    q_bytes = tokens * heads * (512 + 64) * 2
    macs = jobs * (64 * candidates * (512 + 64) + 64 * candidates * 512)
    seconds = median_us * 1e-6
    return {
        "jobs": jobs,
        "ideal_gb_s": (kv_bytes + q_bytes) / seconds / 1e9,
        "tflops": 2 * macs / seconds / 1e12,
        "us_per_token": median_us / tokens,
    }


_PERF_CASES = [
    # --- production spec (GLM-5.4 loop slot, scripts/dsa_dual_bank.py) ------
    # Decode: one query row per request, 64 heads (the backend pads any lower
    # head count up to 64), D=512, rope=64, top-K=2048, window=128 (padded to
    # the 128-wide sparse index), page 128, MLA pool as a 576-wide packed view,
    # and hybrid SWA handing bank 2 its own page table.
    (
        "prod-decode-b32",
        dict(
            q_lens=[1] * 32,
            kv_lens=[4096] * 32,
            page_size=128,
            separate_current_table=True,
        ),
        dict(prefix_layers=1, current_layers=1),
    ),
    (
        "prod-decode-b8-kv8k",
        dict(q_lens=[1] * 8, kv_lens=[8192] * 8, page_size=128),
        dict(prefix_layers=1, current_layers=1),
    ),
    # Prefill: a later-cycle slot can carry many rows of one request.
    ("prod-prefill-128", dict(q_lens=[128], kv_lens=[8192], page_size=128), None),
    # --- batch sweep (decode) ----------------------------------------------
    ("decode-b1", dict(q_lens=[1], kv_lens=[4096], page_size=128), None),
    (
        "decode-b4",
        dict(q_lens=[1] * 4, kv_lens=[8192, 4096, 2048, 1024], page_size=128),
        None,
    ),
    ("decode-b8", dict(q_lens=[1] * 8, kv_lens=[4096] * 8, page_size=128), None),
    ("decode-b16", dict(q_lens=[1] * 16, kv_lens=[2048] * 16, page_size=128), None),
    ("decode-b32", dict(q_lens=[1] * 32, kv_lens=[1024] * 32, page_size=128), None),
    ("decode-b64", dict(q_lens=[1] * 64, kv_lens=[512] * 64, page_size=128), None),
    ("decode-b128", dict(q_lens=[1] * 128, kv_lens=[1024] * 128, page_size=128), None),
    # --- prefill sizes ------------------------------------------------------
    ("prefill-16", dict(q_lens=[16], kv_lens=[6000], page_size=128), None),
    ("prefill-64", dict(q_lens=[64], kv_lens=[1024], page_size=128), None),
    ("prefill-512", dict(q_lens=[512], kv_lens=[8192], page_size=128), None),
    # --- KV length extremes -------------------------------------------------
    ("long-kv-64k", dict(q_lens=[1], kv_lens=[65536], page_size=128), None),
    ("short-kv-128", dict(q_lens=[1], kv_lens=[128], page_size=128), None),
    ("single-key", dict(q_lens=[1], kv_lens=[1], page_size=128), None),
    # --- paging / metadata --------------------------------------------------
    ("page-1", dict(q_lens=[2, 1], kv_lens=[70, 33], page_size=1), None),
    (
        "split-tables",
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
        ),
        None,
    ),
    (
        "padded-batch",
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, pad_rows=2),
        None,
    ),
    (
        "graph-pad-b32",
        dict(q_lens=[1] * 31, kv_lens=[2048] * 31, page_size=128, pad_rows=1),
        None,
    ),
    # --- pool layouts -------------------------------------------------------
    (
        "packed-576",
        dict(q_lens=[1, 1], kv_lens=[4096, 2048], page_size=128),
        dict(prefix_layers=1, current_layers=1),
    ),
    (
        "packed-1728",
        dict(q_lens=[1, 1], kv_lens=[4096, 2048], page_size=128),
        dict(prefix_layers=3, current_layers=1, prefix_slot=2),
    ),
]


_PERF_CSV_FIELDS = (
    "kernel_sha",
    "git_rev",
    "case",
    "impl",
    "tokens",
    "jobs",
    "rounds",
    "warmup",
    "active",
    "mean_us",
    "median_us",
    "min_us",
    "max_us",
    "cv_pct",
    "graph_rounds",
    "graph_median_us",
    "graph_min_us",
    "graph_max_us",
    "graph_cv_pct",
    "graph_over_eager",
    "us_per_token",
    "ideal_gb_s",
    "tflops",
    "device",
    "freq_current_mhz",
    "freq_nominal_mhz",
    "timestamp",
)


def _perf_csv_resolve(path):
    """Keep one matrix history per file, without mixing in another schema."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                header = next(csv.reader(stream), None)
        except (OSError, csv.Error):
            header = None
        if header and list(header) != list(_PERF_CSV_FIELDS):
            alt = path.with_name(f"{path.stem}_perf_matrix{path.suffix}")
            print(
                f"  note: {path.name} holds another schema; history goes to {alt.name}"
            )
            return alt
    return path


def _perf_csv_previous(path, case, impl, sha):
    """Newest row of a different kernel hash: the build to compare against."""
    try:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error):
        return None
    match = None
    for row in rows:
        if row.get("case") != case or row.get("impl") != impl:
            continue
        if row.get("kernel_sha") == sha:
            continue
        match = row
    return match


def _perf_csv_append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(_PERF_CSV_FIELDS))
        if write_header:
            writer.writeheader()
        writer.writerow({key: row[key] for key in _PERF_CSV_FIELDS})


@requires_npu
@pytest.mark.extra_checks
def test_perf_matrix(request):
    """One command, many shapes, repeated rounds, profiler analysis, cross-build delta.

    Never fails: a case that cannot run is reported and skipped, and no
    measured value is asserted. See the section comment for the command line
    and for what each printed column means.
    """
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    rounds = int(os.environ.get("LOOPLM_PERF_ROUNDS", "20"))
    # NPU graph replay is the production decode path (SGLang captures one graph
    # per shape and replays it), so it is measured by default next to eager.
    # LOOPLM_PERF_MODE=graph runs replays only: no eager launch is timed at all.
    mode = os.environ.get("LOOPLM_PERF_MODE", "").strip().lower()
    if mode not in ("both", "eager", "graph"):
        mode = "both" if os.environ.get("LOOPLM_PERF_GRAPH", "1") != "0" else "eager"
    want_eager = mode in ("both", "eager")
    want_graph = mode in ("both", "graph")
    graph_rounds = int(os.environ.get("LOOPLM_PERF_GRAPH_ROUNDS", "0")) or rounds
    warmup = int(os.environ.get("LOOPLM_PERF_WARMUP", "5"))
    active = int(os.environ.get("LOOPLM_PERF_ACTIVE", "10"))
    with_ref = os.environ.get("LOOPLM_PERF_REF") == "1"
    # _ONLY takes exact case names, fnmatch globs, or a trailing-dash prefix
    # shorthand ("prod-" == "prod-*"), comma separated, e.g. "prod-,decode-*".
    # Timing is read from the profiler, so selecting cases is the only way to
    # profile just a few shapes.
    only = []
    for token in os.environ.get("LOOPLM_PERF_ONLY", "").split(","):
        token = token.strip()
        if token:
            only.append(f"{token}*" if token.endswith("-") else token)
    cases = [
        case
        for case in _PERF_CASES
        if not only or any(fnmatch.fnmatchcase(case[0], pattern) for pattern in only)
    ]
    csv_path = request.config.getoption("csv_path")
    csv_path = _perf_csv_resolve(csv_path) if csv_path else None
    prof_root = Path(
        request.config.getoption("prof_dir") or (Path.cwd() / "profilings")
    ).resolve()

    sha, rev = _kernel_sha(), _git_rev()
    nominal_mhz, current_mhz = _npu_freq_mhz()
    device_name = torch.npu.get_device_name()
    print()
    print("=" * 118)
    print("looplm_dual_bank_sparse_attention performance matrix")
    print(f"  device      : {device_name}")
    print(f"  freq MHz    : nominal {nominal_mhz}   current {current_mhz}")
    print(f"  kernel sha  : {sha}   git {rev}")
    print(
        f"  sampling    : {rounds} rounds x (warmup {warmup} + active {active}) per case, impl cce"
        f"{' + ref torch_native' if with_ref else ''}"
    )
    print(f"  profiling   : {prof_root}")
    if only:
        print(
            f"  cases       : {len(cases)}/{len(_PERF_CASES)} selected by"
            f" LOOPLM_PERF_ONLY={','.join(only)}"
        )
    print(
        f"  csv         : {csv_path or '(disabled: pass --csv-path to keep history)'}"
    )
    print(
        "  knobs       : LOOPLM_PERF_ROUNDS / _WARMUP / _ACTIVE / _ONLY=name/glob/prefix-,.. /"
        " _REF=1 / _MODE=both|eager|graph / _GRAPH_ROUNDS=n"
    )
    print("=" * 118)

    def build_case(case, cfg, pack):
        """Build one case's static NPU inputs and its eager executor."""
        full = dict(cfg, **CCE_DIMS)
        data = generate_dual_bank_data(**full)
        if pack:
            data, _storage = _pack_pools(data, **pack)
        data = _to_npu(data)
        tokens = int(data["query"].shape[0])
        executor = make_executor(
            looplm_dual_bank_sparse_attention,
            kwargs=data,
            impl="cce",
            impl_ref="torch_native",
        )
        return tokens, executor, data

    def measure_callable(case, callable_, count):
        """Run `callable_` `count` times under the profiler; median launch each round."""
        measured = []
        for index in range(count):
            directory = prof_root / f"perf_matrix_{case}_r{index}_{time.time_ns()}"
            # benchmark_npu produces the trace; its own average divides by a
            # fixed `active`, so the per-call value is re-derived below from the
            # individual launch rows (median) plus their captured count.
            benchmark_npu(callable_, directory, warmup=warmup, active=active)
            launches = _launch_durations(directory)
            if launches:
                measured.append((statistics.median(launches), len(launches), directory))
        if not measured:
            raise RuntimeError("profiler captured no launch rows")
        return measured

    def summarize(measured):
        """Median round of a measurement: value, stats, profiler dir, count."""
        samples = [us for us, _, _ in measured]
        order = sorted(range(len(samples)), key=lambda i: samples[i])
        median_index = order[len(order) // 2]
        return {
            "samples": samples,
            "captured": [count for _, count, _ in measured],
            "median_index": median_index,
            "stats": _stats(samples),
            "dir": measured[median_index][2],
        }

    # Drift sentinel: the same tiny case measured before and after the matrix,
    # in the same mode that is being measured. A chip that slows down mid-run
    # (frequency, thermal, another tenant) would make the later cases look worse
    # for reasons unrelated to the kernel. Fewer rounds keep it affordable.
    # Under a case filter it is skipped so the run profiles only the cases asked
    # for; a handful of shapes cannot hide a drift anyway.
    sentinel_rounds = min(rounds, 5)
    graph_pool = None
    drift_before = None

    def sentinel_median(tag):
        nonlocal graph_pool
        _tokens, executor, _data = build_case("sentinel", _PERF_CASES[0][1], None)
        if want_eager:
            rounds_data = measure_callable(f"{tag}-eager", executor, sentinel_rounds)
        else:
            if graph_pool is None:
                import torch_npu  # noqa: F401

                graph_pool = torch.npu.graph_pool_handle()
            npu_graph, keepalive = _capture_graph(executor, pool=graph_pool)
            rounds_data = measure_callable(
                f"{tag}-graph", npu_graph.replay, sentinel_rounds
            )
            del keepalive, npu_graph
        return statistics.median(summarize(rounds_data)["samples"])

    if only:
        print("  drift sentinel: skipped (case filter active)")
    else:
        try:
            drift_before = sentinel_median("sentinel-before")
        except Exception as error:
            print(f"  drift sentinel unavailable: {type(error).__name__}: {error}")

    results = []
    failures = []
    started = time.time()
    for case, cfg, pack in cases:
        full = dict(cfg, **CCE_DIMS)
        try:
            tokens, executor, data = build_case(case, cfg, pack)
            eager = (
                summarize(measure_callable(case, executor, rounds))
                if want_eager
                else None
            )
            # Graph replay of the same static inputs: capture once (SGLang's
            # recipe), then time replays only. A case whose capture fails keeps
            # its eager number and is reported as skipped, never as a failure.
            graph_stats = None
            graph_note = ""
            if want_graph:
                keepalive = None
                try:
                    if graph_pool is None:
                        import torch_npu  # noqa: F401

                        graph_pool = torch.npu.graph_pool_handle()
                    npu_graph, keepalive = _capture_graph(executor, pool=graph_pool)
                    graph_stats = summarize(
                        measure_callable(
                            f"{case}-graph", npu_graph.replay, graph_rounds
                        )
                    )
                    # The captured output must outlive every replay; the replays
                    # are done here, so it can be released with the graph.
                    del keepalive, npu_graph
                except Exception as error:
                    graph_note = f"graph skipped: {type(error).__name__}: {error}"
                    print(f"        {graph_note}")
            primary = eager if want_eager else graph_stats
            if primary is None:
                raise RuntimeError(f"no measurement available ({graph_note})")
            samples = primary["samples"]
            captured = primary["captured"]
            median_index = primary["median_index"]
            stats = primary["stats"]
            derived = _derived(full, tokens, stats["median"])
            ref_note = ""
            if with_ref and want_eager:
                ref = make_executor(
                    looplm_dual_bank_sparse_attention,
                    kwargs=data,
                    impl="torch_native",
                    impl_ref="torch_native",
                )
                ref_us = benchmark_npu(
                    ref, prof_root / f"perf_matrix_{case}_ref", warmup=2, active=3
                )
                ref_note = (
                    f"  ref {ref_us:.1f}us ({ref_us / statistics.median(samples):.2f}x)"
                )
        except Exception as error:  # never fail a perf probe
            failures.append(f"{case}: {type(error).__name__}: {error}")
            print(
                f"  [{len(results) + len(failures)}/{len(cases)}] {case}: SKIP {error}"
            )
            continue

        delta, change = "no baseline", None
        if csv_path:
            previous = _perf_csv_previous(csv_path, case, "cce", sha)
            if previous:
                try:
                    column = "median_us" if want_eager else "graph_median_us"
                    old = float(previous.get(column) or "")
                    change = (stats["median"] - old) / old * 100.0
                    same_sampling = previous.get("rounds") == str(
                        rounds
                    ) and previous.get("active") == str(active)
                    tag = (
                        "~same"
                        if abs(change) <= 2.0
                        else ("WORSE" if change > 0 else "BETTER")
                    )
                    delta = (
                        f"vs {previous.get('kernel_sha', '?'):<9} {change:+.1f}% {tag}"
                        f"{'' if same_sampling else ' (diff sampling)'}"
                    )
                except (KeyError, TypeError, ValueError, ZeroDivisionError):
                    delta = "unreadable baseline"

        try:
            pipes = _pipe_summary(primary["dir"])
        except Exception:  # profiler layout differences are not failures
            pipes = []
        pipe_name, pipe_total, pipe_count, pipe_ratios = (
            pipes[0] if pipes else ("-", 0.0, 0, {})
        )
        results.append(
            {
                "case": case,
                "tokens": tokens,
                "samples": samples,
                "eager": eager,
                "mode": mode,
                "captured": captured,
                "median_index": median_index,
                "stats": stats,
                "derived": derived,
                "delta": delta,
                "change": change,
                "pipe_name": pipe_name,
                "pipe_total": pipe_total,
                "pipe_count": pipe_count,
                "pipe_ratios": pipe_ratios,
                "ref_note": ref_note,
                "graph": graph_stats,
                "graph_note": graph_note,
            }
        )
        marks = [
            f"{value:.1f}{'*' if index == median_index else ''}"
            for index, value in enumerate(samples)
        ]
        print(
            f"  [{len(results) + len(failures)}/{len(cases)}] {case}: "
            f"median {stats['median']:.1f} us over {rounds} rounds (* = reported)"
        )
        for start in range(0, len(marks), 10):
            prefix = "        rounds: " if start == 0 else "                "
            print(
                prefix + "  ".join(f"{mark:>7}" for mark in marks[start : start + 10])
            )
        if any(count != active for count in captured):
            off = ", ".join(
                f"r{index}={count}"
                for index, count in enumerate(captured)
                if count != active
            )
            print(
                f"        capture: expected {active} launches per round, got {off}"
                " (median of launches is used, so the value stays valid)"
            )

        if csv_path:
            try:
                _perf_csv_append(
                    csv_path,
                    {
                        "kernel_sha": sha,
                        "git_rev": rev,
                        "case": case,
                        "impl": "cce",
                        "tokens": tokens,
                        "jobs": derived["jobs"],
                        "rounds": rounds,
                        "warmup": warmup,
                        "active": active,
                        "mean_us": (f"{eager['stats']['mean']:.3f}" if eager else ""),
                        "median_us": (
                            f"{eager['stats']['median']:.3f}" if eager else ""
                        ),
                        "min_us": f"{eager['stats']['lo']:.3f}" if eager else "",
                        "max_us": f"{eager['stats']['hi']:.3f}" if eager else "",
                        "cv_pct": f"{eager['stats']['cv']:.2f}" if eager else "",
                        "graph_rounds": graph_rounds if graph_stats else "",
                        "graph_median_us": (
                            f"{graph_stats['stats']['median']:.3f}"
                            if graph_stats
                            else ""
                        ),
                        "graph_min_us": (
                            f"{graph_stats['stats']['lo']:.3f}" if graph_stats else ""
                        ),
                        "graph_max_us": (
                            f"{graph_stats['stats']['hi']:.3f}" if graph_stats else ""
                        ),
                        "graph_cv_pct": (
                            f"{graph_stats['stats']['cv']:.2f}" if graph_stats else ""
                        ),
                        "graph_over_eager": (
                            f"{graph_stats['stats']['median'] / eager['stats']['median']:.3f}"
                            if graph_stats and eager
                            else ""
                        ),
                        "us_per_token": f"{derived['us_per_token']:.3f}",
                        "ideal_gb_s": f"{derived['ideal_gb_s']:.2f}",
                        "tflops": f"{derived['tflops']:.3f}",
                        "device": device_name,
                        "freq_current_mhz": current_mhz,
                        "freq_nominal_mhz": nominal_mhz,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                )
            except OSError as error:
                print(f"{'':<15}csv: not written ({error})")
        del data

    wall = time.time() - started
    print("-" * 118)
    print("PERFORMANCE REPORT  (NPU device task time, lower is better)")
    print(
        f"  env      : {device_name}   freq {current_mhz}/{nominal_mhz} MHz   "
        f"kernel {sha}   git {rev}"
    )
    print(
        f"  sampling : {rounds} rounds x (warmup {warmup} + active {active}),"
        f" mode {mode}"
        + (f" (graph {graph_rounds} rounds)" if want_graph else "")
        + "; each case reports its median round and profiles that same round"
    )
    print()
    table_rows = []
    for row in sorted(results, key=lambda item: item["case"]):
        stats, derived = row["stats"], row["derived"]
        cells = [
            row["case"],
            row["tokens"],
            derived["jobs"],
            f"{stats['median']:.1f}",
            f"{stats['lo']:.1f}",
            f"{stats['hi']:.1f}",
            f"{stats['cv']:.1f}",
        ]
        if want_eager and want_graph:
            cells += [
                f"{row['graph']['stats']['median']:.1f}" if row["graph"] else "-",
                (
                    f"{row['graph']['stats']['median'] / stats['median']:.2f}x"
                    if row["graph"] and row["eager"]
                    else "-"
                ),
            ]
        cells += [
            f"{derived['us_per_token']:.2f}",
            f"{stats['median'] / max(1, derived['jobs']):.2f}",
            f"{derived['ideal_gb_s']:.1f}",
            f"{derived['tflops']:.2f}",
            _bottleneck(row["pipe_ratios"]),
            row["delta"] + row["ref_note"],
        ]
        table_rows.append(cells)

    headers = ["case", "tok", "jobs", "med us", "min us", "max us", "cv%"]
    aligns = ["<", ">", ">", ">", ">", ">", ">"]
    if want_eager and want_graph:
        headers += ["graph us", "g/e"]
        aligns += [">", ">"]
    headers += ["us/tok", "us/job", "GB/s", "TFLOPS", "pipe", "delta"]
    aligns += [">", ">", ">", ">", "<", "<"]
    for line in _format_table(headers, table_rows, aligns=aligns):
        print(line)

    print()
    if results:
        buckets = {}
        for row in results:
            label = _bottleneck(row["pipe_ratios"]).split()[0]
            buckets[label] = buckets.get(label, 0) + 1
        census = ", ".join(
            f"{name} {count}"
            for name, count in sorted(buckets.items(), key=lambda kv: -kv[1])
        )
        print(f"  bottleneck census: {census}")
        decode_rows = [
            row
            for row in results
            if row["case"].startswith("decode-")
            or row["case"].startswith("prod-decode")
        ]
        if len(decode_rows) > 1:
            scaling = "  ".join(
                f"b{row['tokens']}={row['derived']['us_per_token']:.1f}"
                for row in sorted(decode_rows, key=lambda item: item["tokens"])
            )
            print(
                f"  {'graph' if not want_eager else ''} decode scaling"
                f" (us/token, kv_len varies per case): {scaling}"
            )
        no_baseline = sum(1 for row in results if row["change"] is None)
        worse = [
            row for row in results if row["change"] is not None and row["change"] > 2.0
        ]
        better = [
            row for row in results if row["change"] is not None and row["change"] < -2.0
        ]
        same = len(results) - len(worse) - len(better) - no_baseline
        print(
            f"  vs previous build: {len(worse)} worse, {len(better)} better, "
            f"{same} within +-2%, {no_baseline} without baseline"
        )
        for row in sorted(worse, key=lambda item: -item["change"])[:5]:
            print(f"    WORSE  {row['case']:<17}{row['change']:+7.1f}%")
        for row in sorted(better, key=lambda item: item["change"])[:5]:
            print(f"    BETTER {row['case']:<17}{row['change']:+7.1f}%")
        noisy = [row for row in results if row["stats"]["cv"] > 5.0]
        print(
            "  noisy cases (cv>5%): "
            + (", ".join(row["case"] for row in noisy) if noisy else "none")
        )
        captures = [count for row in results for count in row["captured"]]
        if captures:
            print(
                f"  profiler capture: {min(captures)}..{max(captures)} launches per"
                f" round (median {statistics.median(captures):.0f}, expected {active});"
                " a fixed-divisor average would be scaled by captured/expected"
            )
        if want_graph:
            graph_rows = [row for row in results if row["graph"]]
            skipped = len(results) - len(graph_rows)
            if graph_rows and want_eager:
                ratios = [
                    row["graph"]["stats"]["median"] / row["eager"]["stats"]["median"]
                    for row in graph_rows
                    if row["eager"]
                ]
                print(
                    f"  npu graph: {len(graph_rows)} cases captured over"
                    f" {graph_rounds} rounds, {skipped} skipped;"
                    f" graph/eager median {statistics.median(ratios):.2f}x"
                    f" (best {min(ratios):.2f}x, worst {max(ratios):.2f}x)"
                )
            elif graph_rows:
                print(
                    f"  npu graph: {len(graph_rows)} cases captured over"
                    f" {graph_rounds} rounds, {skipped} skipped (graph-only mode)"
                )
            else:
                print(
                    "  npu graph: capture unavailable"
                    + (", eager timings only" if want_eager else "")
                )

    drift = "not measured"
    if drift_before is not None:
        try:
            drift_after = sentinel_median("sentinel-after")
            change = (drift_after - drift_before) / drift_before * 100.0
            verdict = (
                "stable" if abs(change) <= 3.0 else "DRIFT: re-measure before judging"
            )
            drift = (
                f"{drift_before:.1f} -> {drift_after:.1f} us ({change:+.1f}%) {verdict}"
            )
        except Exception as error:
            drift = f"unavailable ({type(error).__name__})"
    print(f"  drift sentinel: {drift}")

    if results:
        print()
        print("  profiler, median round per case:")
        profile_rows = []
        for row in sorted(results, key=lambda item: item["case"]):
            ratios = row["pipe_ratios"]
            shown = (
                ", ".join(
                    f"{key}={value:.2f}" for key, value in sorted(ratios.items())[:6]
                )
                or "-"
            )
            average = (
                row["pipe_total"] / row["pipe_count"] if row["pipe_count"] else 0.0
            )
            profile_rows.append(
                [
                    row["case"],
                    row["pipe_name"][:24],
                    row["pipe_count"],
                    f"{average:.1f}",
                    shown,
                ]
            )
        for line in _format_table(
            ["case", "op", "n", "avg us", "pipe ratios"],
            profile_rows,
            aligns=["<", "<", ">", ">", "<"],
        ):
            print(line)

    summary_path = (
        csv_path.with_name(f"{csv_path.stem}_summary{csv_path.suffix}")
        if csv_path
        else prof_root / "looplm_perf_summary.csv"
    )
    summary_note = ""
    if results:
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with summary_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "kernel_sha",
                        "git_rev",
                        "case",
                        "tokens",
                        "jobs",
                        "rounds",
                        "warmup",
                        "active",
                        "median_us",
                        "mean_us",
                        "min_us",
                        "max_us",
                        "cv_pct",
                        "graph_rounds",
                        "graph_median_us",
                        "graph_min_us",
                        "graph_max_us",
                        "graph_cv_pct",
                        "graph_over_eager",
                        "captured_min",
                        "captured_max",
                        "us_per_token",
                        "us_per_job",
                        "ideal_gb_s",
                        "tflops",
                        "busiest_pipe",
                        "delta_pct",
                        "delta_tag",
                        "device",
                        "freq_current_mhz",
                        "freq_nominal_mhz",
                        "timestamp",
                    ],
                )
                writer.writeheader()
                for row in sorted(results, key=lambda item: item["case"]):
                    stats, derived = row["stats"], row["derived"]
                    if row["change"] is None:
                        delta_pct, delta_tag = "", "no baseline"
                    else:
                        delta_pct = f"{row['change']:.2f}"
                        delta_tag = (
                            "same"
                            if abs(row["change"]) <= 2.0
                            else ("worse" if row["change"] > 0 else "better")
                        )
                    writer.writerow(
                        {
                            "kernel_sha": sha,
                            "git_rev": rev,
                            "case": row["case"],
                            "tokens": row["tokens"],
                            "jobs": derived["jobs"],
                            "rounds": rounds,
                            "warmup": warmup,
                            "active": active,
                            "median_us": (
                                f"{row['eager']['stats']['median']:.3f}"
                                if row["eager"]
                                else ""
                            ),
                            "mean_us": (
                                f"{row['eager']['stats']['mean']:.3f}"
                                if row["eager"]
                                else ""
                            ),
                            "min_us": (
                                f"{row['eager']['stats']['lo']:.3f}"
                                if row["eager"]
                                else ""
                            ),
                            "max_us": (
                                f"{row['eager']['stats']['hi']:.3f}"
                                if row["eager"]
                                else ""
                            ),
                            "cv_pct": (
                                f"{row['eager']['stats']['cv']:.2f}"
                                if row["eager"]
                                else ""
                            ),
                            "graph_rounds": graph_rounds if row["graph"] else "",
                            "graph_median_us": (
                                f"{row['graph']['stats']['median']:.3f}"
                                if row["graph"]
                                else ""
                            ),
                            "graph_min_us": (
                                f"{row['graph']['stats']['lo']:.3f}"
                                if row["graph"]
                                else ""
                            ),
                            "graph_max_us": (
                                f"{row['graph']['stats']['hi']:.3f}"
                                if row["graph"]
                                else ""
                            ),
                            "graph_cv_pct": (
                                f"{row['graph']['stats']['cv']:.2f}"
                                if row["graph"]
                                else ""
                            ),
                            "graph_over_eager": (
                                f"{row['graph']['stats']['median'] / row['eager']['stats']['median']:.3f}"
                                if row["graph"] and row["eager"]
                                else ""
                            ),
                            "captured_min": min(row["captured"]),
                            "captured_max": max(row["captured"]),
                            "us_per_token": f"{derived['us_per_token']:.3f}",
                            "us_per_job": f"{stats['median'] / max(1, derived['jobs']):.3f}",
                            "ideal_gb_s": f"{derived['ideal_gb_s']:.2f}",
                            "tflops": f"{derived['tflops']:.3f}",
                            "busiest_pipe": _bottleneck(row["pipe_ratios"]),
                            "delta_pct": delta_pct,
                            "delta_tag": delta_tag,
                            "device": device_name,
                            "freq_current_mhz": current_mhz,
                            "freq_nominal_mhz": nominal_mhz,
                            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        }
                    )
            summary_note = f"  summary csv: {summary_path}"
        except OSError as error:
            summary_note = f"  summary csv: not written ({error})"
    if summary_note:
        print(summary_note)

    print()
    print(
        f"  totals   : {len(results)} measured, {len(failures)} skipped, "
        f"wall {wall:.1f}s"
    )
    if failures:
        for line in failures:
            print(f"    skipped: {line}")
    print(
        "  how to read: med/min/max/cv over rounds; us/tok and us/job normalise by"
        " row and 64-head job;"
    )
    print(
        "               GB/s and TFLOPS are ideal-traffic upper bounds (masked rows"
        " read the cached pool row 0)."
    )
    print("  compare builds: same command on the other build with the same --csv-path.")
    print("=" * 118)
