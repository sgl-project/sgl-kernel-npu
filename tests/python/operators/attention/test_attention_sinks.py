import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(1, 128), (17, 256)]


def generate_data(query_len, context_len, prefill, dtype):
    torch.manual_seed(42)
    batch, q_heads, kv_heads, dim, page_size = 2, 64, 8, 64, 128
    pages = (context_len + page_size - 1) // page_size
    query = torch.randn(
        batch * query_len if prefill else batch, q_heads * dim, dtype=dtype
    )
    k = torch.randn(batch * pages, page_size, kv_heads, dim, dtype=dtype)
    v = torch.randn_like(k)
    sinks = torch.randn(q_heads, dtype=dtype)
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    context = torch.full((batch,), context_len, dtype=torch.int32)
    lengths = torch.full((batch,), query_len, dtype=torch.int32)
    return query, k, v, sinks, lengths, table, context


@pytest.mark.parametrize(
    "query_len,context_len,prefill,window,dtype",
    [
        pytest.param(
            1, 128, False, -1, torch.bfloat16, id="gpt-oss-120b-tp1-decode-full"
        ),
        pytest.param(
            1, 257, False, 128, torch.bfloat16, id="gpt-oss-120b-tp1-decode-window"
        ),
        pytest.param(
            17, 256, True, -1, torch.bfloat16, id="gpt-oss-120b-tp1-prefill-full"
        ),
        pytest.param(
            17, 257, True, 128, torch.bfloat16, id="gpt-oss-120b-tp1-prefill-window"
        ),
    ],
)
def test_attention_sinks(query_len, context_len, prefill, window, dtype):
    from sgl_kernel_npu.operators.attention import (
        attention_sinks,
        attention_sinks_prefill,
    )

    q, k, v, sinks, lengths, table, context = generate_data(
        query_len, context_len, prefill, dtype
    )
    args = (
        (q, k, v, sinks)
        + ((lengths,) if prefill else ())
        + (table, context, 64**-0.5, window, 64, 8)
    )
    executor = check_accuracy(
        attention_sinks_prefill if prefill else attention_sinks, args=args
    )
    check_performance(executor, enable_perf=(query_len, context_len) in perf_shape)


def generate_ragged_prefill_data(seq_lens_list, context_lens_list, unused_slot_id):
    torch.manual_seed(42)
    q_heads, kv_heads, dim, page_size = 64, 8, 64, 128
    q = torch.randn(sum(seq_lens_list), q_heads * dim, dtype=torch.bfloat16)
    # Page 3 is filled with NaN; when unused_slot_id=3, the unpatched kernel
    # (over-reading slot 1 with unmasked V loads) fails deterministically via NaN.
    k = torch.randn(4, page_size, kv_heads, dim, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    k[3] = float("nan")
    v[3] = float("nan")
    sinks = torch.randn(q_heads, dtype=torch.bfloat16)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32)
    block_tables = torch.tensor([[0, unused_slot_id], [1, 2]], dtype=torch.int32)
    return q, k, v, sinks, seq_lens, block_tables, context_lens


def generate_nan_kv_data(query_len, context_len, prefill, window):
    q, k, v, sinks, lengths, table, context = generate_data(
        query_len, context_len, prefill, torch.bfloat16
    )
    page_size = k.shape[1]
    assert (
        context_len < page_size
    ), "single-page partial tail required for NaN poisoning"
    k[:, context_len:, :, :] = float("nan")
    v[:, context_len:, :, :] = float("nan")
    if window != -1:
        first_valid = max(context_len - query_len + 1 - window, 0)
        if first_valid > 0:
            k[:, :first_valid, :, :] = float("nan")
            v[:, :first_valid, :, :] = float("nan")
    return q, k, v, sinks, lengths, table, context


@pytest.mark.parametrize(
    "seq_lens_list,context_lens_list,unused_slot_id",
    [
        # Full tile ending on exact page boundary (113 + 16 = 129 > 128); covers
        # combined page_num + masked-load behavior with unused_slot_id=3 -> NaN page.
        pytest.param([16, 16], [128, 256], 3, id="ragged-exact-page-boundary-nan"),
        # Tail tile of length 1 (120 + 16 = 136 > 128); covers combined ragged-tail
        # page_num + masked-load behavior with unused_slot_id=3 -> NaN page.
        pytest.param([17, 16], [120, 256], 3, id="ragged-tail-tile-boundary-nan"),
        # Exercises SGLang's -1 sentinel in unused slot 1 under the combined
        # page_num + masked-load fix (does not independently isolate page_num).
        pytest.param(
            [16, 16],
            [128, 256],
            -1,
            id="ragged-exact-page-boundary-sentinel",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_attention_sinks_prefill_ragged_page_boundary(
    seq_lens_list, context_lens_list, unused_slot_id
):
    from sgl_kernel_npu.operators.attention import attention_sinks_prefill

    q, k, v, sinks, seq_lens, block_tables, context_lens = generate_ragged_prefill_data(
        seq_lens_list, context_lens_list, unused_slot_id
    )
    executor = check_accuracy(
        attention_sinks_prefill,
        args=(
            q,
            k,
            v,
            sinks,
            seq_lens,
            block_tables,
            context_lens,
            64**-0.5,
            -1,
            64,
            8,
        ),
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "query_len,context_len,prefill,window",
    [
        # Uninitialized NaN tail slots past context_len must not poison decode or prefill outputs.
        pytest.param(1, 100, False, -1, id="decode-partial-page-nan-tail"),
        pytest.param(16, 100, True, -1, id="prefill-partial-page-nan-tail"),
        # Sliding-window out-of-window NaN slots must also be masked to 0.0 on load.
        pytest.param(
            1,
            100,
            False,
            64,
            id="decode-window-nan-outside",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            16,
            100,
            True,
            64,
            id="prefill-window-nan-outside",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_attention_sinks_unused_kv_nan(query_len, context_len, prefill, window):
    from sgl_kernel_npu.operators.attention import (
        attention_sinks,
        attention_sinks_prefill,
    )

    q, k, v, sinks, lengths, table, context = generate_nan_kv_data(
        query_len, context_len, prefill, window
    )
    args = (
        (q, k, v, sinks)
        + ((lengths,) if prefill else ())
        + (table, context, 64**-0.5, window, 64, 8)
    )
    executor = check_accuracy(
        attention_sinks_prefill if prefill else attention_sinks, args=args
    )
    check_performance(executor, enable_perf=False)
