"""ERNIE55-Flash sparse MLA and sink regressions with synthetic inputs."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

_STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.012, rtol=0.02)}


PERF_CASES = {(1, 8, True, 2176, False), (128, 8, False, 2176, False)}


def generate_data(tokens, heads, paged, width=2176, *, multi=False):
    """Gather a strided history and the contiguous tail from reversed pages."""
    with torch.device("cpu"):
        gen = torch.Generator().manual_seed(42)
        size = 4096 if width == 2176 else 128
        pages = size // 64
        batch = 2 if multi else 1
        q = torch.randn(tokens, heads, 576, generator=gen).bfloat16()
        k = torch.randn(batch * pages, 64, 1, 576, generator=gen).bfloat16()
        table = (
            torch.arange(batch * pages, dtype=torch.int32).flip(0).reshape(batch, pages)
        )
        cache = k if paged else k.flip(0).flatten(0, 1)
        sink = torch.linspace(-90, 90, heads)
        sink[1:3] = torch.tensor([4.0, 5.0])
        ids = torch.zeros(tokens, width, dtype=torch.int32)
        prefix, window = (2048, 128) if width == 2176 else (32, 16)
        lengths = torch.full((tokens,), prefix + window, dtype=torch.int32)
        for r in range(tokens):
            end = size - tokens + r + 1
            ids[r, :prefix] = torch.arange(prefix) * (end - window) // prefix
            ids[r, prefix : prefix + window] = torch.arange(end - window, end)
        if tokens and width != 2176:
            # Trailing zeros are deliberately live-looking padding.
            lengths[0] = 0
        if multi:
            ids[:, 0] = torch.tensor([7, 7, 23])
            lengths.fill_(1)
        kv_lens = torch.full((batch,), size, dtype=torch.int32)
        data = dict(
            query=q[..., :512].contiguous(),
            key=cache[..., :512].contiguous(),
            query_rope=q[..., 512:].contiguous(),
            key_rope=cache[..., 512:].contiguous(),
            indices=ids,
            lengths=lengths,
            sink=sink,
            scale_value=576**-0.5,
            actual_seq_lengths_query=torch.tensor(
                [1, tokens] if multi else [tokens], dtype=torch.int32
            ),
            actual_seq_lengths_kv=(
                kv_lens if paged else kv_lens.cumsum(0, dtype=torch.int32)
            ),
            block_table=table if paged else None,
        )
        return {
            k: v.npu() if isinstance(v, torch.Tensor) else v for k, v in data.items()
        }


@pytest.mark.parametrize(
    "tokens,heads,paged,width,multi",
    [
        pytest.param(1, 8, True, 2176, False, id="ernie55-flash-decode-2048-plus-128"),
        pytest.param(
            128, 8, False, 2176, False, id="ernie55-flash-prefill-2048-plus-128"
        ),
        pytest.param(3, 32, True, 128, False, id="empty-row-and-padded-tail"),
        pytest.param(3, 8, True, 640, True, id="two-requests-reversed-pages"),
        pytest.param(3, 8, False, 640, True, id="two-requests-cumulative-kv"),
        pytest.param(
            5,
            8,
            False,
            128,
            False,
            id="partial-triton-tile",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_sparse_mla_with_sink(tokens, heads, paged, width, multi):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(tokens, heads, paged, width, multi=multi)
    executor = check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)
    check_performance(
        executor, enable_perf=(tokens, heads, paged, width, multi) in PERF_CASES
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case",
    [
        "heads",
        "page",
        "missing",
        "batch",
        "table",
        "empty-kv",
        "dtype",
        "scale",
        "bool-scale",
        "float-ids",
        "bool-ids",
    ],
)
def test_invalid_metadata(case):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(3, 8, True, 128)
    if case == "heads":
        data["query"] = data["query"][:, :1].expand(-1, 65, -1)
    elif case == "page":
        data["key"] = data["key"][:, :17]
    elif case == "missing":
        data["actual_seq_lengths_query"] = None
    elif case == "batch":
        data["actual_seq_lengths_kv"] = data["actual_seq_lengths_kv"].repeat(2)
    elif case == "table":
        data["block_table"] = data["block_table"].flatten()
    elif case == "empty-kv":
        for name in ("key", "key_rope"):
            data[name] = data[name][:0]
    elif case == "dtype":
        data["lengths"] = data["lengths"].long()
    elif case in ("float-ids", "bool-ids"):
        data["indices"] = data["indices"].to(
            torch.float32 if case == "float-ids" else torch.bool
        )
    elif case == "bool-scale":
        data["scale_value"] = True
    else:
        data["scale_value"] = float("nan")
    impl, _ = get_test_impls()
    fn = require_test_impl(sparse_mla_with_sink, impl)
    with pytest.raises(ValueError):
        fn(**data)


@pytest.mark.extra_checks
@pytest.mark.parametrize("count", [1, 2], ids=["one-key", "two-equal-keys"])
def test_large_equal_logits(count):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(1, 8, False, 128)
    for name in ("query", "key", "query_rope", "key_rope"):
        data[name].zero_()
    data["query"][..., 0] = 8192
    data["key"][..., 0] = 16384
    data["scale_value"] = 1.0
    data["sink"].fill_(2**27)
    data["lengths"].fill_(count)
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "tokens,multi",
    [(3, True), (9, False)],
    ids=["direct-gather-t3-multi-req", "index-select-t9-single-req"],
)
def test_padding_does_not_read_nan_value(tokens, multi):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(tokens, 8, False, 640, multi=multi)
    data["indices"][:, 0] = 7
    data["lengths"].fill_(1)
    data["key"][0].fill_(float("nan"))
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("step", [1, 2], ids=["padded-row-stride", "strided-columns"])
def test_strided_indices_across_tiles(step):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    # Keep trailing positions valid-looking to detect a missing mask on any tile.
    data = generate_data(9, 8, True)
    ids = data["indices"]
    padded = ids.new_empty((9, ids.shape[1] * step + 16))
    view = padded[:, :-16:step]
    view.copy_(ids)
    data["indices"] = view
    data["lengths"] = ids.new_tensor([0, 1, 511, 512, 513, 2047, 2048, 2049, 2176])
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)
    if not get_skip_acc_check():
        torch.testing.assert_close(view, ids)


@pytest.mark.extra_checks
def test_cancelling_values():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(1, 8, False, 128)
    for name in ("query", "key", "query_rope", "key_rope"):
        data[name].zero_()
    data["query"][..., 0] = 24
    data["key"][0, 0, 0] = 1
    data["key"][0, 0, 1] = 8
    data["key"][1, 0, 1] = -21.75
    data["sink"].fill_(-90)
    data["lengths"].fill_(2)
    data["indices"][0, 1] = 1
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
def test_batched_decode_across_chunks():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    batch = 128
    data = generate_data(batch, 8, True)
    table = data["block_table"]
    # Share the cache but give each request a different logical page order.
    rows = torch.arange(batch, device=table.device, dtype=torch.int32)
    data["block_table"] = (table + rows[:, None]) % table.shape[1]
    data["actual_seq_lengths_query"] = rows + 1
    data["actual_seq_lengths_kv"] = data["actual_seq_lengths_kv"].repeat(batch)
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "tokens,width", [(0, 17), (3, 0)], ids=["empty-query", "empty-width"]
)
def test_empty(tokens, width):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(tokens, 8, False, 128)
    data["indices"] = data["indices"][:, :width]
    data["lengths"].zero_()
    data["query"] = data["query"].transpose(1, 2).contiguous().transpose(1, 2)
    fn = require_test_impl(sparse_mla_with_sink, get_test_impls()[0])
    if not get_skip_acc_check():
        out = fn(**data)
        assert out.is_contiguous()
        torch.testing.assert_close(out, torch.zeros_like(data["query"]))


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "width,heads,page,multi,empty",
    [
        pytest.param(1, 3, 16, False, False, id="single-key"),
        pytest.param(17, 128, 48, False, False, id="odd-tail-128-heads"),
        pytest.param(17, 8, 48, True, False, id="strided-table-cross-page"),
        pytest.param(17, 8, 16, False, True, id="empty-rows"),
    ],
)
def test_paged_boundaries(width, heads, page, multi, empty):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(3, heads, True, 128, multi=multi)
    for name in ("key", "key_rope"):
        data[name] = data[name][:, :page].transpose(-1, 1).contiguous().transpose(-1, 1)
    data["query"] = data["query"].transpose(1, 2).contiguous().transpose(1, 2)
    data["indices"] = data["indices"][:, :width]
    data["indices"][:] = page - 8 + torch.arange(width, device=data["query"].device)
    if width > 1:
        data["indices"][:, :3] = -3
    data["lengths"].fill_(0 if empty else width)
    data["actual_seq_lengths_kv"].fill_(2 * page)
    table = data["block_table"]
    data["block_table"] = table.repeat_interleave(2, dim=1)[:, ::2]
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
def test_empty_requests():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(3, 8, False, 640, multi=True)
    ids = data["indices"]
    data["actual_seq_lengths_query"] = ids.new_tensor([0, 1, 1, 3])
    data["actual_seq_lengths_kv"] = ids.new_tensor([0, 128, 128, 256])
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
def test_cpu_rejected():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    impl, _ = get_test_impls()
    if impl == "torch_native":
        pytest.skip("The native backend supports CPU")
    fn = require_test_impl(sparse_mla_with_sink, impl)
    data = generate_data(1, 8, False, 128)
    with pytest.raises(ValueError, match="NPU"):
        fn(**{k: v.cpu() if torch.is_tensor(v) else v for k, v in data.items()})


@pytest.mark.extra_checks
def test_negative_indices_across_tiles():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(3, 8, False)
    data["indices"][1, ::2] = -3
    data["indices"][2, 512::2] = -3
    data["indices"][0].fill_(-1)
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)
