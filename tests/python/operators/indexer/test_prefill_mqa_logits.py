# SPDX-License-Identifier: Apache-2.0
"""Token-major prefill with shared pages, partial blocks and nonzero offsets."""

from importlib.util import find_spec

import pytest
import torch

from tests.python.operators.indexer._mqa import check_scheduled_logits
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Page size, query rows, logical width per request.
perf_shape = [(64, 128, 4096), (128, 128, 4096)]
sparse_perf_shape = [(128, 32, 17408, 2048, 8)]
gather_perf_shape = [(64, 128), (128, 272)]
small_shapes = [(64, 6, 512), (128, 6, 512)]


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")


@pytest.mark.parametrize("page_size,num_pages", [(64, 5), (128, 5)] + gather_perf_shape)
def test_gather_mqa_pages(page_size, num_pages):
    from sgl_kernel_npu.operators.indexer import gather_mqa_pages

    cache = torch.randint(
        256, (num_pages + 3, page_size * 68), dtype=torch.uint8, device="cpu"
    )
    pages = torch.randperm(num_pages + 3, device="cpu")[:num_pages].int()
    pages[-1] = pages[0]
    executor = check_accuracy(gather_mqa_pages, (cache.npu(), pages.npu()))
    check_performance(executor, enable_perf=(page_size, num_pages) in gather_perf_shape)


def generate_data(page_size, rows, width):
    gen = torch.Generator(device="cpu").manual_seed(137)

    def packed(*shape, low=0, high=256):
        return torch.randint(
            low, high, shape, generator=gen, device="cpu", dtype=torch.uint8
        )

    if rows == 6:
        # Two requests share the first page. The second starts at a nonzero
        # offset and ends in a partial block. Row zero has no visible keys.
        pages = torch.tensor([4, 1, 4, 6, 3], device="cpu")
        starts = (
            torch.tensor([0, 0, 0, 0, 2, 2], dtype=torch.int32, device="cpu")
            * page_size
        )
        lengths = torch.tensor(
            [0, 1, 8, page_size + 3, 2 * page_size + 1, 3 * page_size - 3],
            dtype=torch.int32,
            device="cpu",
        )
    else:
        pages = torch.randperm(2 * width // page_size, generator=gen, device="cpu")
        offset = torch.arange(rows // 2, device="cpu", dtype=torch.int32)
        starts = torch.tensor(
            [0, width], dtype=torch.int32, device="cpu"
        ).repeat_interleave(rows // 2)
        lengths = (width - rows // 2 + offset).repeat(2)

    # Build token-major inputs independently of the gather backend.
    npage = pages.numel() + 3
    keys = packed(npage, page_size, 64)[pages].reshape(-1, 64)
    key_scales = packed(npage, page_size, 4, low=124, high=131)[pages].reshape(-1, 4)
    inputs = (
        packed(rows, 32, 64).npu(),
        packed(rows, 32, 2, 2, low=124, high=131).npu(),
        torch.randn(rows, 32, generator=gen, device="cpu").bfloat16().npu(),
        (keys.npu(), key_scales.npu()),
    )
    return inputs, starts, lengths


@pytest.mark.parametrize("page_size,rows,width", small_shapes + perf_shape)
def test_prefill_mqa_logits(page_size, rows, width):
    if find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    from sgl_kernel_npu.operators.indexer import prefill_mqa_logits

    inputs, starts, lengths = generate_data(page_size, rows, width)
    args = (*inputs, starts.npu(), (starts + lengths).npu(), width)

    def visible(scores):
        assert scores.shape == (rows, width) and scores.device == inputs[0].device
        return scores.cpu()[torch.arange(width, device="cpu") < lengths[:, None]]

    executor = check_accuracy(
        prefill_mqa_logits,
        args,
        standard={"torch.bfloat16": AccuracyStandard(atol=0, rtol=0)},
        result_transform=visible,
    )
    check_performance(executor, enable_perf=(page_size, rows, width) in perf_shape)


@pytest.mark.parametrize(
    "page_size,rows,width,capacity,size",
    [(*shape, 8, 8) for shape in small_shapes]
    + [(128, 6, 512, 4096, 8), (128, 6, 512, 4095, 16)]
    + sparse_perf_shape,
)
def test_prefill_sparse_mqa_logits(page_size, rows, width, capacity, size):
    if find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    from sgl_kernel_npu.operators.indexer import (
        prefill_sparse_mqa_logits,
        prefill_sparse_mqa_logits_metadata,
    )

    inputs, starts, lengths = generate_data(page_size, rows, width)
    # Select the last blocks, so compact and logical indices differ.
    skip = ((lengths + size - 1) // size - capacity).clamp_min(0)
    local = skip[:, None] + torch.arange(capacity, device="cpu", dtype=torch.int32)
    # Packed requests pad unused entries with the request's first block.
    local.masked_fill_(local * size >= lengths[:, None], 0)
    absolute = local + (starts // size)[:, None]
    meta_args = (
        starts.npu(),
        (starts + lengths).npu(),
        inputs[3][0].size(0),
        absolute.npu(),
        size,
    )
    check_scheduled_logits(
        prefill_sparse_mqa_logits,
        inputs,
        prefill_sparse_mqa_logits_metadata,
        meta_args,
        lengths - skip * size,
        enable_perf=(page_size, rows, width, capacity, size) in sparse_perf_shape,
    )


@pytest.mark.parametrize("size", [8, 16])
def test_prefill_sparse_unaligned_starts(size):
    if find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    from sgl_kernel_npu.operators.indexer import (
        prefill_sparse_mqa_logits,
        prefill_sparse_mqa_logits_metadata,
    )

    inputs, _, _ = generate_data(64, 2, 512)
    # Row 0 skips the middle block and ends in a partial block. Row 1
    # selects two full blocks with a different offset within the first block.
    starts = torch.tensor([size + 3, 4 * size + 1], dtype=torch.int32, device="npu")
    ends = starts + torch.tensor(
        [2 * size + 3, 2 * size], dtype=torch.int32, device="npu"
    )
    blocks = torch.tensor([[1, 3], [4, 5]], dtype=torch.int32, device="npu")
    check_scheduled_logits(
        prefill_sparse_mqa_logits,
        inputs,
        prefill_sparse_mqa_logits_metadata,
        (starts, ends, inputs[3][0].size(0), blocks, size),
        torch.tensor([size + 3, 2 * size], device="cpu"),
        enable_perf=False,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("capacity,size", [(0, 8), (4097, 8), (4096, 16), (1, 4)])
def test_prefill_sparse_capacity(capacity, size):
    from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits_metadata

    starts = torch.zeros(1, device="npu", dtype=torch.int32)
    blocks = torch.zeros((1, capacity), device="npu", dtype=torch.int32)
    with pytest.raises(ValueError, match="blocks|capacity"):
        prefill_sparse_mqa_logits_metadata(starts, starts, 64, blocks, size)


@pytest.mark.extra_checks
def test_prefill_packed_inputs():
    from sgl_kernel_npu.operators.indexer import prefill_mqa_logits

    (q, scales, weights, (k, sf)), starts, lengths = generate_data(64, 6, 512)
    for query, scale, keys, key_scales in [
        (q.float(), scales, k, sf),
        (q[..., :32], scales, k, sf),
        (q, scales.int(), k, sf),
        (q, scales.flatten(2), k, sf),
        (q, scales, k.float(), sf),
        (q, scales, k[:, :32], sf),
        (q, scales, k, sf.int()),
        (q, scales, k, sf[:-1]),
    ]:
        with pytest.raises(ValueError, match="packed uint8"):
            prefill_mqa_logits(
                query,
                scale,
                weights,
                (keys, key_scales),
                starts.npu(),
                (starts + lengths).npu(),
                512,
            )
