# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 paged index scoring and ordered selection."""

from importlib.util import find_spec

import pytest
import torch

from tests.python.operators.indexer._mqa import check_scheduled_logits
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(128, 1), (64, 1), (64, 4)]
sparse_perf_shape = [(128, 1), (128, 4)]
topk_perf_shape = [(32, 4096, 2048), (128, 16384, 512)]


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")


def generate_data(page_size, verify):
    # Eight requests. Adjacent verification rows share pages. The last
    # request is padding and the first has more than 2048 blocks of 8.
    end = torch.tensor([17351, 16555, 3409, 523, 192, 31, 15, 0], device="cpu")
    rows, heads = end.numel() * verify, 32
    npage = 18432 // page_size
    generator = torch.Generator(device="cpu").manual_seed(93)

    def u8(*shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cpu", generator=generator
        )

    lengths = (end[:, None] - torch.arange(verify - 1, -1, -1, device="cpu")).clamp_min(
        0
    )
    owners = torch.arange(end.numel(), device="cpu").repeat_interleave(verify)
    pages = torch.stack(
        [torch.randperm(npage, device="cpu", generator=generator) for _ in end]
    )[owners]
    keys = u8(npage, page_size * 64)
    sf = u8(npage, page_size * 4, low=124, high=131)
    inputs = (
        u8(rows, heads, 64),
        u8(rows, heads, 2, 2, low=124, high=131),
        torch.randn(rows, heads, device="cpu", generator=generator).bfloat16(),
        torch.cat((keys, sf), dim=1),
    )
    metadata = lengths.reshape(-1, 1), pages, owners
    return tuple(t.npu() for t in inputs), tuple(t.int().npu() for t in metadata)


@pytest.mark.parametrize("page_size,verify", [(128, 1), (64, 1), (128, 4), (64, 4)])
def test_paged_mqa_logits(page_size, verify):
    if find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    from sgl_kernel_npu.operators.indexer import (
        paged_mqa_logits,
        paged_mqa_logits_metadata,
    )

    inputs, rows = generate_data(page_size, verify)

    check_scheduled_logits(
        paged_mqa_logits,
        inputs,
        paged_mqa_logits_metadata,
        (*rows, inputs[0].size(1)),
        rows[0],
        enable_perf=(page_size, verify) in perf_shape,
    )


@pytest.mark.parametrize("verify", [1, 4])
def test_paged_sparse_mqa_logits(verify):
    if find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    from sgl_kernel_npu.operators.indexer import (
        paged_sparse_mqa_logits,
        paged_sparse_mqa_logits_metadata,
    )

    page_size, block_size, capacity = 128, 8, 2048
    inputs, rows = generate_data(page_size, verify)
    lengths = rows[0].cpu()
    # Keep the last blocks, including the partial final one. In the longest
    # rows this makes compact column zero differ from logical column zero.
    skipped = ((lengths + block_size - 1) // block_size - capacity).clamp_min(0)
    ids = skipped + torch.arange(capacity, dtype=torch.int32, device="cpu")
    blocks = ids.masked_fill(
        ids * block_size >= lengths, torch.iinfo(torch.int32).max
    ).npu()

    check_scheduled_logits(
        paged_sparse_mqa_logits,
        inputs,
        paged_sparse_mqa_logits_metadata,
        (*rows, page_size, blocks, block_size),
        lengths - skipped * block_size,
        enable_perf=(page_size, verify) in sparse_perf_shape,
    )


@pytest.mark.parametrize(
    "rows,width,k",
    [(4, 512, 2048), (4, 512, 4097), (4, 2048, 512), (4, 4096, 2048), (4, 4096, 4096)]
    + topk_perf_shape,
)
def test_indexer_topk(rows, width, k):
    if find_spec("deep_select") is None:
        pytest.skip("requires DeepSelect")
    from sgl_kernel_npu.operators.indexer import indexer_topk

    # Distinct, finite BF16 bit patterns avoid ambiguous ties. Exercise
    # both padded strides and a requested width larger than the input.
    scores = (torch.randperm(width, device="cpu").short() + 0x3000).view(torch.bfloat16)
    lengths = torch.tensor([0, 17, width - 1, width], dtype=torch.int32, device="npu")
    lengths = lengths.repeat(rows // 4)
    logits = torch.nn.functional.pad(scores.repeat(rows, 1), (0, 512)).npu()[:, :width]
    args = logits, lengths, k
    executor = check_accuracy(indexer_topk, args)
    check_performance(executor, enable_perf=(rows, width, k) in topk_perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("capacity", [0, 15, 2064])
def test_paged_sparse_capacity(capacity):
    from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

    _, rows = generate_data(128, 1)
    blocks = torch.zeros((8, capacity), device="npu", dtype=torch.int32)
    with pytest.raises(ValueError, match="blocks|capacity"):
        paged_sparse_mqa_logits_metadata(*rows, 128, blocks, 8)


@pytest.mark.extra_checks
def test_indexer_topk_limit():
    from sgl_kernel_npu.operators.indexer import indexer_topk

    logits = torch.empty((1, 4608), dtype=torch.bfloat16, device="npu")
    lengths = torch.tensor([4608], dtype=torch.int32, device="npu")
    with pytest.raises(ValueError, match="4096"):
        indexer_topk(logits, lengths, 4097)
