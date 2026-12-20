import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.deep_gemm import operand, require_arch35, require_deep_gemm
from tests.python.utils.performance import check_performance

perf_shape = [(128, 8, 128, 4096)]
paged_perf_shape = [(32, 8, 128, 64, 128)]


def generate_data(shape, kind):
    torch.manual_seed(42)
    tokens, heads, dim, length = shape
    q = operand((tokens, heads, dim), kind, packed_scales=True)
    kv = operand((length, dim), kind, packed_scales=True)
    weights = torch.randn((tokens, heads), dtype=torch.bfloat16)
    starts = torch.arange(tokens, dtype=torch.int32) % 7
    ends = torch.full_like(starts, length)
    return q, kv, weights, starts, ends


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize(
    "shape,block_size",
    [
        ((3, 4, 64, 129), None),
        *((shape, size) for shape in perf_shape for size in (None, 8, 16)),
    ],
)
def test_mqa_logits(require_deep_gemm, shape, kind, block_size):
    from sgl_kernel_npu.operators.indexer import mqa_logits

    tokens, _, _, length = shape
    q, kv, weights, starts, ends = generate_data(shape, kind)
    kwargs = {}
    if block_size:
        # Every second block, skipping the final partial block.
        blocks = torch.arange(0, length // block_size - 1, 2, dtype=torch.int32)
        kwargs = dict(block_size=block_size, block_indices=blocks.repeat(tokens, 1))

    def valid(y):
        if block_size:
            return y
        return y[torch.arange(length)[None, :] < (ends - starts)[:, None]]

    executor = check_accuracy(
        mqa_logits,
        args=(q, kv, weights, starts, ends),
        kwargs=kwargs,
        result_transform=valid,
    )
    check_performance(executor, enable_perf=shape in perf_shape and block_size != 8)


def test_sparse_tail_and_padding(require_deep_gemm):
    from sgl_kernel_npu.operators.indexer import mqa_logits

    # Block size 8, start 1. Block 2 starts at key 17 and ends at key 19.
    # The second row uses one block and ignores the trailing sentinel.
    q, kv, weights, _, _ = generate_data((2, 8, 128, 32), "fp4")
    starts = torch.tensor([1, 0], dtype=torch.int32)
    ends = torch.tensor([20, 5], dtype=torch.int32)
    blocks = torch.tensor([[0, 2], [0, -1]], dtype=torch.int32)
    check_accuracy(
        mqa_logits,
        args=(q, kv, weights, starts, ends, blocks, 8),
        result_transform=lambda y: torch.cat((y[0, :11], y[1, :5])),
    )


def generate_paged_data(shape, kind):
    torch.manual_seed(31)
    tokens, heads, dim, pages, page_size = shape
    q = operand((tokens, 1, heads, dim), kind, packed_scales=True)
    data, scales = operand((pages, page_size, dim), kind, packed_scales=True)
    raw = torch.cat([t.view(torch.uint8).flatten(1) for t in (data, scales)], dim=1)
    cache = raw.view(pages, page_size, 1, -1)
    weights = torch.randn((tokens, heads), dtype=torch.bfloat16)
    requests = torch.arange(tokens, dtype=torch.int32) // 2
    table = torch.stack(
        [torch.randperm(pages, dtype=torch.int32) for _ in range(tokens // 2)]
    ).repeat_interleave(2, dim=0)
    lengths = (
        pages * page_size - 1 + (torch.arange(tokens, dtype=torch.int32) % 2)[:, None]
    )
    return q, cache, weights, lengths, table, requests


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("shape", [(32, 8, 128, 64, 64), *paged_perf_shape])
def test_paged_mqa_logits(require_deep_gemm, kind, shape):
    from sgl_kernel_npu.operators.indexer import paged_mqa_logits

    q, cache, weights, lengths, table, requests = generate_paged_data(shape, kind)
    valid = torch.arange(table.size(1) * cache.size(1))[None, :] < lengths
    executor = check_accuracy(
        paged_mqa_logits,
        args=(q, cache, weights, lengths, table, requests),
        result_transform=lambda y: y[valid],
    )
    check_performance(executor, enable_perf=shape in paged_perf_shape)


def test_paged_mqa_invalid_cache(require_arch35):
    from sgl_kernel_npu.operators.indexer import paged_mqa_logits

    q, cache, weights, lengths, table, requests = generate_paged_data(
        (2, 8, 128, 2, 64), "fp8"
    )
    with pytest.raises(ValueError, match="contiguous uint8"):
        paged_mqa_logits(q, cache.transpose(0, 1), weights, lengths, table, requests)


def test_mqa_invalid_bounds(require_arch35):
    from sgl_kernel_npu.operators.indexer import mqa_logits

    q = operand((2, 8, 128), "fp8", packed_scales=True)
    kv = operand((128, 128), "fp8", packed_scales=True)
    weights = torch.ones(2, 8, dtype=torch.bfloat16)
    starts = torch.zeros(2, dtype=torch.int32)
    with pytest.raises(ValueError, match="one start and end"):
        mqa_logits(q, kv, weights, starts, starts[:1])
