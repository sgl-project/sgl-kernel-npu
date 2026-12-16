"""GLM-5.4 looplm_dual_bank_sparse_attention accuracy and performance tests (arch35)."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

CCE_DIMS = dict(heads=64, d=512, dr=64, topk=2048, window=128)

_STANDARD = {
    "torch.float32": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2),
}
_MAX_STANDARD = {"torch.float32": AccuracyStandard(atol=2e-4, rtol=2e-4)}
_QUANT_STANDARD = {"torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=5e-2)}

# Packed fp8 KV record: [latent 512B e4m3 | rope 128B bf16 | 4 x fp32 scale].
FP8_RECORD_BYTES = 656
FP8_LATENT = 512
FP8_ROPE_BYTES = 128
FP8_SCALE_OFF = 640
FP8_MAX = 448.0

PRODUCTION_CASE = dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128)
perf_shape = [PRODUCTION_CASE]

# GLM-5.4 surrogate dimensions (CCE_DIMS); token and page counts are
# representative decode/prefill scenarios, not captured SGLang calls.
_CASES = [
    (PRODUCTION_CASE, "glm54-decode-b2", False),
    (
        dict(q_lens=[1, 1, 1], kv_lens=[2048, 128, 1], page_size=128),
        "kv-shorter-than-topk",
        False,
    ),
    (
        dict(q_lens=[4, 2], kv_lens=[300, 129], page_size=64),
        "page-64",
        False,
    ),
    (
        dict(q_lens=[3], kv_lens=[3], page_size=128),
        "window-crosses-start",
        False,
    ),
    (
        dict(
            q_lens=[2, 2],
            kv_lens=[500, 400],
            page_size=128,
            mask_all_rows=(1, 2),
        ),
        "masked-rows",
        False,
    ),
    (
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, pad_rows=2),
        "padded-batch",
        False,
    ),
    (
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
        ),
        "separate-block-tables",
        False,
    ),
    (
        dict(
            q_lens=[1] * 8,
            kv_lens=[4096, 3000, 2049, 1025, 300, 129, 128, 1],
            page_size=128,
        ),
        "glm54-batch8-mixed",
        True,
    ),
    (
        dict(q_lens=[2, 1], kv_lens=[70, 33], page_size=1),
        "page-1",
        False,
    ),
    (
        dict(q_lens=[2, 2], kv_lens=[8193, 4097], page_size=128),
        "kv-tail-page",
        False,
    ),
    (
        dict(q_lens=[16], kv_lens=[6000], page_size=128),
        "glm54-prefill-16",
        True,
    ),
    (
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            seed=1,
            profile="outlier",
        ),
        "outlier-values",
        True,
    ),
    (
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            seed=2,
            profile="large",
        ),
        "large-logits",
        True,
    ),
    (
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            index_span=0.02,
        ),
        "sparse-topk-span",
        True,
    ),
]
CASES = [
    pytest.param(
        case,
        id=name,
        marks=pytest.mark.extra_checks if extra else (),
    )
    for case, name, extra in _CASES
]
RAW_CASES = [case for case, _, _ in _CASES]
RAW_CASE_IDS = [name for _, name, _ in _CASES]


def _draw_values(shape, dtype, profile):
    if profile == "normal":
        return torch.randn(shape, dtype=dtype)
    if profile == "large":
        return torch.randn(shape, dtype=dtype) * 4
    if profile == "outlier":
        base = torch.randn(shape, dtype=dtype)
        spikes = torch.rand(shape) < 0.01
        return torch.where(spikes, base * 8, base)
    raise ValueError(f"unknown profile {profile!r}")


def _quantize_latent(kv):
    shape = kv.shape
    flat = kv.float().reshape(-1, FP8_LATENT)
    blocks = flat.reshape(-1, FP8_LATENT // 128, 128)
    amax = blocks.abs().amax(-1).clamp_min(1e-12)
    scales = amax / FP8_MAX
    codes = (blocks / scales.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    codes = codes.to(torch.float8_e4m3fn).view(torch.uint8)
    return codes.reshape(shape), scales.reshape(*shape[:-1], FP8_LATENT // 128)


def _pack_fp8(data, row_pad=0):
    packed = dict(data)
    pitch = FP8_RECORD_BYTES + row_pad
    for bank in ("prefix", "current"):
        kv, kr = data[f"{bank}_kv"], data[f"{bank}_kr"]
        pages, page_size = kv.shape[0], kv.shape[1]
        codes, scales = _quantize_latent(kv)
        storage = torch.zeros(pages, page_size, 1, pitch, dtype=torch.uint8)
        storage[..., :FP8_LATENT] = codes
        storage[..., FP8_LATENT : FP8_LATENT + FP8_ROPE_BYTES] = (
            kr.reshape(pages, page_size, 1, -1).contiguous().view(torch.uint8)
        )
        storage[..., FP8_SCALE_OFF:FP8_RECORD_BYTES] = scales.contiguous().view(
            torch.uint8
        )
        if row_pad:
            record = torch.as_strided(
                storage,
                (pages, page_size, 1, FP8_RECORD_BYTES),
                (page_size * pitch, pitch, pitch, 1),
            )
        else:
            record = storage
        packed[f"{bank}_kv"] = record
        packed[f"{bank}_kr"] = torch.empty(pages, page_size, 1, 0, dtype=torch.bfloat16)
    return packed


def _pack_pools(
    data, *, prefix_layers=1, current_layers=1, prefix_slot=0, current_slot=0
):
    packed = dict(data)
    d, dr = data["prefix_kv"].shape[-1], data["prefix_kr"].shape[-1]
    row = d + dr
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
    return packed


def generate_data(case, kv_format="bf16"):
    """Build one GLM-5.4 TND fixture.

    ``case`` supplies ``q_lens``/``kv_lens``/``page_size`` plus optional modes:
    fully masked or padded rows, per-bank page tables, value profiles, sparse
    top-k spans, empty banks, packed fp8 records and strided pool views.
    """
    from sgl_kernel_npu.operators.attention import (
        build_loop_window_indices,
        looplm_dual_bank_sparse_attention,
    )

    # Resolve the configured implementation before building arch-specific
    # fixtures; NPU fp8 casts are unsupported on arch22.
    require_test_impl(looplm_dual_bank_sparse_attention, get_test_impls()[0])

    q_lens = list(case["q_lens"])
    kv_lens = list(case["kv_lens"])
    page_size = case.get("page_size", 128)
    seed = case.get("seed", 42)
    mask_all_rows = case.get("mask_all_rows", ())
    pad_rows = case.get("pad_rows", 0)
    separate_current_table = case.get("separate_current_table", False)
    profile = case.get("profile", "normal")
    index_span = case.get("index_span")
    empty_bank = case.get("empty_bank")

    heads, d, dr = CCE_DIMS["heads"], CCE_DIMS["d"], CCE_DIMS["dr"]
    topk, window = CCE_DIMS["topk"], CCE_DIMS["window"]

    torch.npu.manual_seed(seed)
    batch, tokens = len(q_lens), sum(q_lens)
    pages_per_req = [(length + page_size - 1) // page_size for length in kv_lens]
    max_pages = max(pages_per_req)
    total_pages = sum(pages_per_req) + 1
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
        "query": _draw_values((tokens, heads, d), torch.bfloat16, profile),
        "query_rope": _draw_values((tokens, heads, dr), torch.bfloat16, profile),
        "prefix_kv": _draw_values(
            (pool_pages, page_size, 1, d), torch.bfloat16, profile
        ),
        "prefix_kr": _draw_values(
            (pool_pages, page_size, 1, dr), torch.bfloat16, profile
        ),
        "current_kv": _draw_values(
            (pool_pages, page_size, 1, d), torch.bfloat16, profile
        ),
        "current_kr": _draw_values(
            (pool_pages, page_size, 1, dr), torch.bfloat16, profile
        ),
        "block_table": block_table,
        "actual_seq_qlen": torch.tensor(q_lens, dtype=torch.int64)
        .cumsum(0)
        .to(torch.int32),
        "actual_seq_lengths_kv": torch.tensor(kv_lens, dtype=torch.int32),
        "scale": 1.0 / 16.0,
    }
    if separate_current_table:
        current_perm = torch.randperm(total_pages)
        current_table = torch.zeros(batch, max_pages, dtype=torch.int32)
        offset = 0
        for b in range(batch):
            current_table[b, : pages_per_req[b]] = current_perm[
                offset : offset + pages_per_req[b]
            ].int()
            offset += pages_per_req[b]
        data["current_block_table"] = current_table

    request_of_row = [b for b, ql in enumerate(q_lens) for _ in range(ql)]
    topk_indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    for t in range(tokens):
        if t in mask_all_rows:
            continue
        b = request_of_row[t]
        span = int(kv_lens[b])
        if index_span is not None:
            span = max(1, int(span * index_span))
        n = min(topk, span)
        topk_indices[t, 0, :n] = torch.randperm(span)[:n].int()
    if empty_bank in ("bank1", "both"):
        topk_indices.fill_(-1)
    data["topk_indices"] = topk_indices

    positions = torch.cat(
        [torch.arange(int(kl) - int(ql), int(kl)) for ql, kl in zip(q_lens, kv_lens)]
    )
    window_indices = build_loop_window_indices(positions, window)
    for t in mask_all_rows:
        window_indices[t] = -1
    if empty_bank in ("bank2", "both"):
        window_indices.fill_(-1)
    data["window_indices"] = window_indices

    if pad_rows:
        pad_query = _draw_values((pad_rows, heads, d), torch.bfloat16, profile)
        pad_rope = _draw_values((pad_rows, heads, dr), torch.bfloat16, profile)
        pad_topk = torch.zeros(pad_rows, 1, topk, dtype=torch.int32)
        pad_window = build_loop_window_indices(
            torch.zeros(pad_rows, dtype=torch.long), window
        )
        data["query"] = torch.cat([data["query"], pad_query])
        data["query_rope"] = torch.cat([data["query_rope"], pad_rope])
        data["topk_indices"] = torch.cat([data["topk_indices"], pad_topk])
        data["window_indices"] = torch.cat([data["window_indices"], pad_window])

    if kv_format == "fp8":
        return _pack_fp8(data, case.get("row_pad", 0))
    if case.get("packed_pool"):
        return _pack_pools(data, **case["packed_pool"])
    return data


def _batch_of_singles(requests, page_size=128):
    parts = [
        generate_data(
            dict(
                q_lens=[req["q_len"]],
                kv_lens=[req["kv_len"]],
                page_size=page_size,
                seed=req["seed"],
                profile=req.get("profile", "normal"),
                index_span=req.get("index_span"),
                separate_current_table=True,
            )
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


def _permute_pages(data, seed):
    out = dict(data)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for bank, table_key in (
        ("prefix", "block_table"),
        ("current", "current_block_table"),
    ):
        pool_kv, pool_kr = data[f"{bank}_kv"], data[f"{bank}_kr"]
        pages, device = pool_kv.shape[0], pool_kv.device
        perm = torch.randperm(pages, generator=generator, device="cpu").to(device)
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


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_sparse_attention(case, kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(case, kv_format)
    executor = check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )
    check_performance(executor, enable_perf=case in perf_shape)


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_split_k(kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(PRODUCTION_CASE, kv_format)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs={**data, "enable_split_k": True},
        standard=_STANDARD,
    )


EMPTY_BANK_CASES = [
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[300, 200], page_size=128, empty_bank="bank1"),
        id="empty-bank1",
    ),
    pytest.param(
        dict(q_lens=[2, 2], kv_lens=[500, 400], page_size=128, empty_bank="bank2"),
        id="empty-bank2",
    ),
]


@pytest.mark.parametrize("case", EMPTY_BANK_CASES)
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_empty_banks(case, kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(case, kv_format)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_large_logits_empty_bank1(kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(
        dict(q_lens=[1], kv_lens=[2000], page_size=128, empty_bank="bank1"),
        kv_format,
    )
    data["query"] = (data["query"].float() * 60).to(data["query"].dtype)
    assert data["query"].float().abs().max().item() > 100
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_cumulative_ends_empty_request(kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(
        dict(
            q_lens=[1, 2, 0, 0],
            kv_lens=[3000, 2600, 128, 1],
            page_size=128,
            separate_current_table=True,
        ),
        kv_format,
    )
    assert data["actual_seq_qlen"].tolist() == [1, 3, 3, 3]
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_empty_banks_exact(kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(
        dict(q_lens=[2, 1], kv_lens=[300, 200], page_size=128, empty_bank="both"),
        kv_format,
    )
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    out, max_values, sums = looplm_dual_bank_sparse_attention(**data, impl=impl)
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.isinf(max_values).all() and (max_values < 0).all()
    assert torch.equal(sums, torch.zeros_like(sums))


@pytest.mark.parametrize(
    "case",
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
def test_looplm_dual_bank_softmax_max_is_tight(case):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(case)
    impl, impl_ref = get_test_impls()
    if get_skip_acc_check():
        require_test_impl(looplm_dual_bank_sparse_attention, impl)
        return
    require_distinct_impls(looplm_dual_bank_sparse_attention, impl, impl_ref)
    got = looplm_dual_bank_sparse_attention(**data, impl=impl)
    ref = looplm_dual_bank_sparse_attention(**data, impl=impl_ref)
    assert_accuracy(got[1], ref[1], standard=_MAX_STANDARD, path="max")


def test_looplm_dual_bank_rows_do_not_depend_on_batch_composition():
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    first = dict(q_len=2, kv_len=500, seed=11)
    second = dict(q_len=3, kv_len=300, seed=12)
    alone = _batch_of_singles([first])
    both = _batch_of_singles([first, second])
    swapped = _batch_of_singles([second, first])
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    out_alone, max_alone, sum_alone = looplm_dual_bank_sparse_attention(
        **alone, impl=impl
    )
    out_both, max_both, sum_both = looplm_dual_bank_sparse_attention(**both, impl=impl)
    out_swapped, max_swapped, sum_swapped = looplm_dual_bank_sparse_attention(
        **swapped, impl=impl
    )
    assert torch.equal(out_alone, out_both[:2])
    assert torch.equal(out_alone, out_swapped[3:])
    assert torch.equal(max_alone, max_both[:, :2])
    assert torch.equal(max_alone, max_swapped[:, 3:])
    assert torch.equal(sum_alone, sum_both[:, :2])
    assert torch.equal(sum_alone, sum_swapped[:, 3:])
    check_accuracy(looplm_dual_bank_sparse_attention, kwargs=both, standard=_STANDARD)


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
def test_looplm_dual_bank_packed_pool_views(layers):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    dense = generate_data(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
        )
    )
    packed = _pack_pools(dense, **layers)
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    dense_out = looplm_dual_bank_sparse_attention(**dense, impl=impl)
    packed_out = looplm_dual_bank_sparse_attention(**packed, impl=impl)
    for got, want in zip(packed_out, dense_out):
        assert torch.equal(got, want)
    check_accuracy(looplm_dual_bank_sparse_attention, kwargs=packed, standard=_STANDARD)


@pytest.mark.parametrize(
    "case,kv_format",
    [
        pytest.param(
            dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, pad_rows=2),
            "bf16",
            id="bf16-dense",
        ),
        pytest.param(
            dict(
                q_lens=[2, 1],
                kv_lens=[3000, 2600],
                page_size=128,
                pad_rows=2,
                packed_pool=dict(prefix_layers=3, current_layers=1),
            ),
            "bf16",
            id="bf16-strided",
        ),
        pytest.param(
            dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, pad_rows=2),
            "fp8",
            id="fp8-dense",
        ),
    ],
)
def test_looplm_dual_bank_return_stats_bitwise(case, kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(case, kv_format)
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    out, _, _ = looplm_dual_bank_sparse_attention(**data, impl=impl)
    only = looplm_dual_bank_sparse_attention(**data, impl=impl, return_stats=False)
    assert isinstance(only, torch.Tensor)
    assert torch.equal(only, out)
    real_rows = int(data["actual_seq_qlen"][-1])
    assert float(only[real_rows:].float().abs().max()) == 0.0


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_single_valid_key(kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    case = dict(q_lens=[1], kv_lens=[1], page_size=1, empty_bank="bank2")
    base = generate_data(case)
    data = base if kv_format == "bf16" else _pack_fp8(base)
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    out, _, total = looplm_dual_bank_sparse_attention(**data, impl=impl)
    slot = int(base["block_table"][0, 0])
    if kv_format == "bf16":
        expected = base["prefix_kv"].reshape(-1, CCE_DIMS["d"])[slot]
        assert torch.equal(out[0], expected.reshape(1, -1).expand_as(out[0]))
    else:
        codes, scales = _quantize_latent(base["prefix_kv"])
        expected = (
            codes.view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
            * scales.reshape(-1, 4, 1)
        ).reshape(-1, CCE_DIMS["d"])
        expected_row = expected[slot].to(out.dtype)
        assert_accuracy(
            out[0],
            expected_row.reshape(1, -1).expand_as(out[0]),
            standard=_STANDARD,
        )
    assert torch.equal(total, torch.ones_like(total))


def test_looplm_dual_bank_fp8_global_max_reference_high_spread():
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(
        dict(q_lens=[1], kv_lens=[2000], page_size=128, profile="large")
    )
    q0 = data["query"][0, 0].float()
    data["prefix_kv"] = torch.zeros_like(data["prefix_kv"])
    data["prefix_kr"] = torch.zeros_like(data["prefix_kr"])
    data["current_kv"] = (
        (0.5 * q0)
        .to(data["current_kv"].dtype)
        .expand_as(data["current_kv"])
        .contiguous()
    )
    data["current_kr"] = torch.zeros_like(data["current_kr"])
    assert float(q0 @ q0) * 0.5 * data["scale"] > 88.0
    data = _pack_fp8(data)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )


@pytest.mark.parametrize(
    "row_pad",
    [
        pytest.param(0, id="pitch-656"),
        pytest.param(4, id="pitch-660-16B-offset"),
        pytest.param(16, id="pitch-672-32B-aligned"),
    ],
)
def test_looplm_dual_bank_fp8_record_pitch(row_pad):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data({**PRODUCTION_CASE, "row_pad": row_pad}, "fp8")
    assert data["prefix_kv"].stride(1) == FP8_RECORD_BYTES + row_pad
    assert data["prefix_kv"].shape[-1] == FP8_RECORD_BYTES
    if row_pad:
        assert not data["prefix_kv"].is_contiguous()
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )


def test_looplm_dual_bank_fp8_quantization_bound():
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    dense = generate_data(PRODUCTION_CASE)
    fp8_data = _pack_fp8(dense)
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    out_bf16 = looplm_dual_bank_sparse_attention(**dense, impl=impl, return_stats=False)
    out_fp8 = looplm_dual_bank_sparse_attention(
        **fp8_data, impl=impl, return_stats=False
    )
    assert_accuracy(out_fp8, out_bf16, standard=_QUANT_STANDARD)


@pytest.mark.parametrize(
    "case",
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
def test_looplm_dual_bank_page_relabel_is_bit_identical(case):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data({**case, "separate_current_table": True})
    relabeled = _permute_pages(data, seed=99)
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    original = looplm_dual_bank_sparse_attention(**data, impl=impl)
    relabeled_out = looplm_dual_bank_sparse_attention(**relabeled, impl=impl)
    for got, want in zip(relabeled_out, original):
        assert torch.equal(got, want)
    assert torch.equal(
        looplm_dual_bank_sparse_attention(**data, impl=impl, return_stats=False),
        looplm_dual_bank_sparse_attention(**relabeled, impl=impl, return_stats=False),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("case", RAW_CASES, ids=RAW_CASE_IDS)
def test_looplm_dual_bank_strided_pool_is_bit_identical(case):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    dense = generate_data(case)
    packed = _pack_pools(
        dense, prefix_layers=3, current_layers=2, prefix_slot=1, current_slot=1
    )
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    for got, want in zip(
        looplm_dual_bank_sparse_attention(**packed, impl=impl),
        looplm_dual_bank_sparse_attention(**dense, impl=impl),
    ):
        assert torch.equal(got, want)
    assert torch.equal(
        looplm_dual_bank_sparse_attention(**packed, impl=impl, return_stats=False),
        looplm_dual_bank_sparse_attention(**dense, impl=impl, return_stats=False),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("case", RAW_CASES, ids=RAW_CASE_IDS)
def test_looplm_dual_bank_fp8_strided_pitch_bit_identical(case):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    base = generate_data(case)
    dense = _pack_fp8(base)
    strided = _pack_fp8(base, row_pad=4)
    impl, _ = get_test_impls()
    require_test_impl(looplm_dual_bank_sparse_attention, impl)
    if get_skip_acc_check():
        return
    for got, want in zip(
        looplm_dual_bank_sparse_attention(**strided, impl=impl),
        looplm_dual_bank_sparse_attention(**dense, impl=impl),
    ):
        assert torch.equal(got, want)


@pytest.mark.extra_checks
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"], ids=["bf16", "fp8"])
def test_looplm_dual_bank_1m_kv(kv_format):
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    data = generate_data(dict(q_lens=[1], kv_lens=[1048576], page_size=128), kv_format)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        standard=_STANDARD,
    )
