import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention import build_ngram_attention_mask

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(12, (3, 21000, 21887, 21888), torch.int64)]


def generate_mask_inputs(parents, prefixes, prefix_dtype, kv_len):
    width = len(parents)
    tree = torch.eye(width, dtype=torch.bool, device="cpu")
    for node, parent in enumerate(parents[1:], 1):
        tree[node] |= tree[parent]
    tree = tree.repeat(len(prefixes), 1, 1)
    lengths = torch.tensor(prefixes, dtype=prefix_dtype, device="cpu").npu()
    return tree.npu(), lengths, width, kv_len


@pytest.mark.parametrize(
    "prefixes,d,kv_len",
    [
        pytest.param([], 4, 128, id="empty-batch"),
        pytest.param([3], 1, 128, id="root-only"),
        pytest.param([3, 127], 4, 256, id="mixed-prefix-page-boundary"),
    ],
)
def test_paged_ancestor_mask(prefixes, d, kv_len):
    parents = [-1, 0, 0, 2][:d]
    executor = check_accuracy(
        build_ngram_attention_mask,
        args=generate_mask_inputs(parents, prefixes, torch.int64, kv_len),
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize("impl", ["auto", "torch_native"])
@pytest.mark.parametrize(
    "prefixes,kv_len",
    [
        pytest.param([3, 127], 257, id="active-batch-unaligned-key-tail"),
        pytest.param([], 128, id="empty-active-batch"),
    ],
)
def test_reuses_out_buffer(impl, prefixes, kv_len):
    inputs = generate_mask_inputs([-1, 0, 0, 2], prefixes, torch.int64, kv_len)
    ref_impl = "torch_native" if impl == "auto" else "auto"
    expected = build_ngram_attention_mask(*inputs, impl=ref_impl)
    storage = torch.zeros(
        (len(prefixes) + 1, 1, inputs[2], kv_len), dtype=torch.bool, device="npu"
    )
    out = storage[: len(prefixes)]
    assert build_ngram_attention_mask(*inputs, out=out, impl=impl) is out
    torch.testing.assert_close(out.cpu(), expected.cpu())
    assert not storage[-1].cpu().any()


@pytest.mark.parametrize("invalid", ["shape", "dtype", "device", "stride"])
def test_rejects_incompatible_out_buffer(invalid):
    inputs = generate_mask_inputs([-1, 0], [1], torch.int32, 128)
    out = torch.empty((1, 1, 2, 256), dtype=torch.bool, device="npu")
    if invalid == "dtype":
        out = out[..., :128].contiguous().to(torch.uint8)
    elif invalid == "device":
        out = out[..., :128].contiguous().cpu()
    elif invalid == "stride":
        out = out[..., ::2]
    with pytest.raises(ValueError, match="out must be contiguous bool with shape"):
        build_ngram_attention_mask(*inputs, out=out)


@pytest.mark.parametrize("prefix_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
@pytest.mark.parametrize(
    "prefixes,kv_len",
    [
        pytest.param(
            [3, 127, 1023, 1024],
            1152,
            id="mixed-short-contexts",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            [3, 21000, 21887, 21888], 22016, id="ngram-serving-d12-21k-context"
        ),
    ],
)
def test_paged_ancestor_mask_long_prefix(prefix_dtype, prefixes, kv_len):
    parents = [-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7]
    tree, lengths, d, kv_len = generate_mask_inputs(
        parents, prefixes, prefix_dtype, kv_len
    )

    # Put the tree at the end of its backing allocation to exercise its tail.
    backing = torch.empty(tree.numel() + 17, dtype=torch.bool, device="npu")
    tree_view = backing[-tree.numel() :].view_as(tree)
    tree_view.copy_(tree)
    perf = (d, tuple(prefixes), prefix_dtype) in perf_shape
    executor = check_accuracy(
        build_ngram_attention_mask, args=(tree_view, lengths, d, kv_len)
    )
    check_performance(executor, enable_perf=perf)
