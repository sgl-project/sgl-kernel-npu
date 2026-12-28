"""Check only visible block scores. The aligned suffix is unspecified."""

import pytest
import torch

from tests.python.utils.common import get_test_impls, make_executor
from tests.python.utils.performance import check_performance

PERF_SHAPES = {(4, 32768), (32, 65536)}


def _check(output, logits, lengths, block_size):
    scores, counts = output
    rows, width = logits.shape
    blocks = (width + block_size - 1) // block_size
    assert scores.shape == (rows, (blocks + 511) // 512 * 512)
    assert scores.dtype == torch.bfloat16 and scores.is_contiguous()
    assert scores.device == counts.device == logits.device
    assert counts.shape == (rows,) and counts.dtype == torch.int32
    expected_counts = [(n + block_size - 1) // block_size for n in lengths.tolist()]
    assert counts.tolist() == expected_counts
    scores, logits = scores.cpu(), logits.cpu()
    for row, count in enumerate(expected_counts):
        if not count:
            continue
        full = logits[row, : (count - 1) * block_size].reshape(-1, block_size)
        expected = full.amax(-1).clamp_max(torch.finfo(logits.dtype).max)
        torch.testing.assert_close(scores[row, : count - 1], expected, rtol=0, atol=0)
        assert scores[row, count - 1] == torch.inf


@pytest.mark.parametrize("block_size", [8, 16])
@pytest.mark.parametrize(
    "rows,width",
    [
        pytest.param(0, 17, id="empty-batch", marks=pytest.mark.extra_checks),
        pytest.param(1, 0, id="zero-width", marks=pytest.mark.extra_checks),
        pytest.param(1, 7, id="partial-first-block"),
        pytest.param(16, 16413, id="mixed-lengths-across-16k-tile"),
        pytest.param(4, 32768, id="c1-decode-4x32k"),
        pytest.param(32, 65536, id="c1-verify-32x64k"),
        pytest.param(128, 131072, id="large-128x128k", marks=pytest.mark.extra_checks),
    ],
)
def test_candidate_block_max(rows, width, block_size):
    from sgl_kernel_npu.operators.indexer import candidate_block_max

    logits = torch.randn(rows, width, dtype=torch.bfloat16).npu()
    lengths = torch.full((rows,), width, dtype=torch.int32, device="npu")
    if (rows, width) == (16, 16413):
        visible = [0, 1, 7, 8, 9, 15, 16, 17, 127, 128, 129]
        visible.extend([16383, 16384, 16385, 16412, width])
        lengths.copy_(torch.tensor(visible, dtype=torch.int32))
        logits[-3].fill_(-torch.inf)
        logits[-2].fill_(-3)
        logits[-1, 0] = torch.inf
    args = (logits, lengths, block_size)
    impl, _ = get_test_impls()
    output = candidate_block_max(*args, impl=impl)
    _check(output, *args)
    if (rows, width) in PERF_SHAPES:
        check_performance(
            make_executor(candidate_block_max, args, accuracy_checked=True),
            enable_perf=True,
        )


@pytest.mark.parametrize("block_size", [8, 16])
@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["torch_native", "tilelang"])
def test_candidate_block_max_replay(block_size, impl):
    from sgl_kernel_npu.operators.indexer import candidate_block_max

    if impl == "tilelang":
        from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
        from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

        if (
            get_hardware().generation is not Generation.ARCH35
            or not tilelang_available()
        ):
            pytest.skip("requires TileLang-Ascend on arch35")

    logits = torch.zeros(3, 16416, dtype=torch.bfloat16, device="npu")[:, :16413]
    lengths = torch.full((3,), 16413, dtype=torch.int32, device="npu")
    args = (logits, lengths, block_size)
    candidate_block_max(*args, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = candidate_block_max(*args, impl=impl)

    for visible in ([16413, 7, 0], [16384, 16406, 129], [1, 0, 16413]):
        logits.copy_(torch.randn(logits.shape, dtype=torch.bfloat16))
        lengths.copy_(torch.tensor(visible, dtype=torch.int32))
        graph.replay()
        _check(output, *args)


@pytest.mark.extra_checks
def test_candidate_block_max_disable_tilelang(monkeypatch):
    from sgl_kernel_npu.operators.indexer import candidate_block_max

    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    logits = torch.ones(1, 17, device="npu", dtype=torch.bfloat16)
    lengths = torch.tensor([16], device="npu", dtype=torch.int32)
    _check(candidate_block_max(logits, lengths, 8), logits, lengths, 8)
    with pytest.raises(RuntimeError):
        candidate_block_max(logits, lengths, 8, impl="tilelang")


@pytest.mark.extra_checks
def test_candidate_block_max_invalid_inputs():
    from sgl_kernel_npu.operators.indexer import candidate_block_max

    logits = torch.zeros(2, 32, dtype=torch.bfloat16, device="npu")
    lengths = torch.zeros(2, dtype=torch.int32, device="npu")
    for x, n, size in [
        (logits, lengths, 4),
        (logits.float(), lengths, 8),
        (logits[:, ::2], lengths, 8),
        (logits, lengths.long(), 8),
        (logits, lengths[:1], 8),
        (logits, lengths.cpu(), 8),
    ]:
        with pytest.raises(ValueError):
            candidate_block_max(x, n, size)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "width, block_size", [(7, 8), (8201, 8), (8191, 16), (8192, 8)]
)
def test_candidate_block_max_native_padding(width, block_size, monkeypatch):
    from sgl_kernel_npu.implementation.torch_native.indexer.candidate_block_max import (
        candidate_block_max,
    )

    logits = torch.randn(4, width + 5, dtype=torch.bfloat16)[:, 1 : width + 1]
    logits[0, 0] = torch.inf
    lengths = torch.tensor([width, width - 1, 1, 0], dtype=torch.int32)
    pad = torch.nn.functional.pad
    blocks = (width + block_size - 1) // block_size

    def pad_scores(tensor, padding, *args, **kwargs):
        assert tensor.shape[1] <= blocks
        assert padding[-1] > 0
        return pad(tensor, padding, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "pad", pad_scores)
    _check(
        candidate_block_max(logits, lengths, block_size), logits, lengths, block_size
    )
