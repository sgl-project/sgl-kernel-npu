"""GLM-5.4 looplm_dual_bank_sparse_attention accuracy tests (arch35 only)."""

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


@pytest.mark.parametrize("page_size", [1, 4, 128], ids=["page-1", "page-4", "page-128"])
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
    """Input distributions: normal, uniform, outlier (1% at 8x), large (4x)."""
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
    """Random dual-bank inputs on a shared non-identity page table.

    ``mask_all_rows`` forces rows fully masked; ``pad_rows`` appends DP/graph
    padding; ``separate_current_table`` gives bank 2 its own table; ``profile``
    selects ``_draw_values``; ``index_span`` limits the selectable top-k span.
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
    """Independent union-softmax oracle; no shared code with the reference."""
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


# ---------------------------------------------------------------------------
# Cumulative query lengths: the operator contract, and its equivalence with
# the raw-length prefix sum the adapter used to build on device.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [[2, 1], [3, 5], [2, 0, 2], [0, 0], [64], [1, 1, 1], [2, 1, 0, 0]],
    ids=["2-1", "3-5", "2-0-2", "0-0", "64", "1-1-1", "2-1-0-0"],
)
def test_cumulative_ends_match_raw_prefix_sum(raw):
    """``q_prefix_from_ends(cumsum(raw)) == build_q_prefix(raw)``: the array
    the kernel now reads directly IS the one the old adapter computed."""
    raw_t = torch.tensor(raw, dtype=torch.int32)
    ends = raw_t.cumsum(0).to(torch.int32)
    assert torch.equal(q_prefix_from_ends(ends), build_q_prefix(raw_t))


def test_cumulative_contract_row_ownership():
    """Hand-pinned row ownership: request b owns [ends[b-1], ends[b])."""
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
# The two-pass pipeline adds sparse_flash_attention's bf16 output and the
# npu_attention_update LSE merge on top, so the pipeline comparisons keep the
# shared 5e-2 instead of the kernel-vs-reference bound.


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

# GLM-5.4 production shapes plus page/tile and masking edge cases.
_CCE_CFGS = [
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS),
        id="glm54-decode-b2",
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
        id="glm54-batch8-mixed",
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
        id="glm54-prefill-16",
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
    """Fused CCE kernel vs the torch_native reference across shapes."""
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
    """Split-K output matches the single-pass torch_native reference."""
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


# ---------------------------------------------------------------------------
# Strided KV pools. SGLang hands the operator views, not dense tensors: its MLA
# pool keeps one packed row per token and layer (512 latent + 64 rope), and a
# token-major pool puts all of a token's layers next to each other, so the
# distance between adjacent tokens is a property of the pool, not of the row.
# ---------------------------------------------------------------------------


def _pack_pools(
    data, *, prefix_layers=1, current_layers=1, prefix_slot=0, current_slot=0, row_pad=0
):
    """Re-host the four dense pools as packed token-major views."""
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
    """Packed/strided pool views must match the dense pools bit for bit."""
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
def test_cce_return_stats_bitwise():
    """out-only and three-output launches are bit-identical."""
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
def test_cce_single_valid_key_is_bit_exact():
    """One union candidate: out is the pooled V row and sum is exactly 1.0."""
    data = generate_dual_bank_data(q_lens=[1], kv_lens=[1], page_size=1, **CCE_DIMS)
    # An all -1 window leaves the single top-k entry as the only candidate.
    data["window_indices"] = torch.full_like(data["window_indices"], -1)
    data = _to_npu(data)
    out, _, total = _call_cce(data)
    slot = int(data["block_table"][0, 0])
    expected = data["prefix_kv"].reshape(-1, CCE_DIMS["d"])[slot]
    assert torch.equal(out[0], expected.reshape(1, -1).expand_as(out[0]))
    assert torch.equal(total, torch.ones_like(total))


def test_shared_indexer_indices_deterministic():
    # Indexer-shared scenario: every loop layer of a forward pass reuses the
    # same top-k indices tensor. Indices are pure inputs, so reuse must be
    # bitwise identical to a fresh call with the same values.
    data = generate_dual_bank_data(q_lens=[2, 2], kv_lens=[11, 6], page_size=4)
    first = _call_public(data)
    second = _call_public(data)
    for a, b in zip(first, second):
        assert torch.equal(a, b)
