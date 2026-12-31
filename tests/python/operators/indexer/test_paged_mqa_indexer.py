# SPDX-License-Identifier: Apache-2.0
"""Decode, multi-token verification, padding and replay for the paged indexer."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance

perf_shape = [(8, 4), (256, 4)]
candidate_perf_shape = [(32, 2048, 8), (512, 2048, 8)]


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("batch,verify", [(1, 1), (8, 4), (33, 2), (256, 4)])
def test_prepare_paged_mqa_rows(batch, verify, ratio):
    from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

    final = torch.arange(101, 101 + batch, dtype=torch.int64, device="npu")
    cu = torch.arange(batch + 1, dtype=torch.int32, device="npu") * verify
    pages = torch.arange(batch * 514, dtype=torch.int32, device="npu").view(batch, -1)[
        :, ::2
    ]
    args = final, cu, pages, batch * verify + 2, ratio
    executor = check_accuracy(prepare_paged_mqa_rows, args)
    if executor.accuracy_checked:
        lengths, owners, _ = executor()
        assert lengths[-2:].tolist() == [[0], [0]]
        assert owners[-2:].tolist() == [batch, batch]
    check_performance(executor, enable_perf=(batch, verify) in perf_shape)


@pytest.mark.parametrize(
    "rows,capacity,b", [(3, 3, 8), (3, 3, 16)] + candidate_perf_shape
)
def test_prepare_and_restore(rows, capacity, b):
    from sgl_kernel_npu.operators.indexer import (
        prepare_mqa_candidate_blocks,
        restore_mqa_indices,
    )

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    if rows == 3:
        candidates = i32([[2, 5, 9, -1], [1, 3, -1, -1], [-1] * 4])[:, :3]
        counts, lengths = i32([3, 2, 0]), i32([9 * b + 3, 7 * b, 0])
        data = i32([[0, b + 2, 2 * b + 2, -1, 0], [0, b, 2 * b, 3 * b, 0], [-1] * 5])
        ids = data[:, :4]
    else:
        candidates = torch.arange(capacity, device="npu", dtype=torch.int32).repeat(
            rows, 1
        )
        counts = torch.full((rows,), capacity, dtype=torch.int32, device="npu")
        lengths = counts * b - 3
        # Identity blocks keep the in-place input valid across profiling iterations.
        ids = torch.arange(512, device="npu", dtype=torch.int32).repeat(rows, 1)

    profile = (rows, capacity, b) in candidate_perf_shape
    prepare = check_accuracy(
        prepare_mqa_candidate_blocks, (candidates, counts, lengths, b)
    )
    blocks, compact = prepare()
    check_performance(prepare, enable_perf=profile)
    original = ids.clone()
    restore = check_accuracy(
        restore_mqa_indices,
        kwargs={"indices": ids, "blocks": blocks, "block_size": b},
        mutable_kwargs=("indices",),
    )
    if restore.accuracy_checked and rows == 3:
        assert compact.tolist() == [2 * b + 3, 2 * b, 0]
        assert ids[0].tolist() == [2 * b, 5 * b + 2, 9 * b + 2, -1]
        assert data[:, -1].tolist() == [0, 0, -1]
        ids.copy_(original)
        assert restore().data_ptr() == ids.data_ptr()
    ids.copy_(original)
    check_performance(restore, enable_perf=profile)


@pytest.mark.parametrize("block_size", [8, 16])
@pytest.mark.parametrize("impl", ["auto", "triton", "tilelang"])
def test_restore_mqa_indices_aligned_and_replay(block_size, impl):
    from sgl_kernel_npu.operators.indexer import restore_mqa_indices

    if impl == "tilelang":
        from sgl_kernel_npu.operators.utils.tilelang_utils import (
            tilelang_arch35_api_ready,
        )

        if not tilelang_arch35_api_ready():
            pytest.skip("requires TileLang-Ascend with SimdVF on arch35")

    b = block_size
    candidates = torch.tensor(
        [[9, 7, -1, 2147483647, 2, 5, 0, 4]], dtype=torch.int32, device="npu"
    )
    backing = torch.full((1, 16), 77, dtype=torch.int32, device="npu")
    ids = backing[:, :8]
    # Warm up before graph capture so JIT compilation stays outside capture.
    ids.copy_(torch.tensor([[0, 1, b, 2 * b, -1, 8 * b, 7 * b, 3 * b]]))
    restore_mqa_indices(ids, candidates, b, impl=impl)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = restore_mqa_indices(ids, candidates, b, impl=impl)

    for first_block in (4, 11):
        candidates[0, 0] = first_block
        raw = torch.tensor(
            [[0, 1, b, 2 * b, -1, 8 * b, 7 * b, 3 * b]],
            dtype=torch.int32,
            device="npu",
        )
        ids.copy_(raw)
        graph.replay()
        expected = restore_mqa_indices(raw.clone(), candidates, b, impl="torch_native")
        assert out.data_ptr() == ids.data_ptr()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert backing[:, 8:].tolist() == [[77] * 8]


@pytest.mark.extra_checks
def test_restore_mqa_indices_tilelang_validation_and_fallback(monkeypatch):
    from sgl_kernel_npu.operators.indexer import restore_mqa_indices

    unaligned_blocks = torch.tensor([[2, 5, 9]], dtype=torch.int32, device="npu")
    unaligned_ids = torch.tensor([[0, 8, 16]], dtype=torch.int32, device="npu")
    # auto falls back to Triton cleanly on unaligned strides.
    expected = restore_mqa_indices(
        unaligned_ids.clone(), unaligned_blocks, 8, impl="torch_native"
    )
    torch.testing.assert_close(
        restore_mqa_indices(unaligned_ids.clone(), unaligned_blocks, 8, impl="auto"),
        expected,
        rtol=0,
        atol=0,
    )
    # Explicit tilelang rejects unaligned strides or disabled TileLang.
    with pytest.raises((ValueError, RuntimeError)):
        restore_mqa_indices(unaligned_ids.clone(), unaligned_blocks, 8, impl="tilelang")

    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    aligned_blocks = torch.arange(8, dtype=torch.int32, device="npu").unsqueeze(0)
    aligned_ids = torch.arange(8, dtype=torch.int32, device="npu").unsqueeze(0)
    with pytest.raises(RuntimeError):
        restore_mqa_indices(aligned_ids.clone(), aligned_blocks, 8, impl="tilelang")
    torch.testing.assert_close(
        restore_mqa_indices(aligned_ids.clone(), aligned_blocks, 8, impl="auto"),
        restore_mqa_indices(
            aligned_ids.clone(), aligned_blocks, 8, impl="torch_native"
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("block_size", [8, 16])
@pytest.mark.parametrize("rows,topk_tokens,topk_blocks", [(0, 8, 8), (32, 2048, 1024)])
def test_restore_mqa_indices_tilelang_shapes(
    block_size, rows, topk_tokens, topk_blocks
):
    from sgl_kernel_npu.operators.indexer import restore_mqa_indices
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_arch35_api_ready

    if not tilelang_arch35_api_ready():
        pytest.skip("requires TileLang-Ascend with SimdVF on arch35")

    blocks = torch.randint(
        0, 16384, (rows, topk_blocks), dtype=torch.int32, device="npu"
    )
    if rows:
        blocks[:, -1] = 2147483647
    ids = torch.randint(
        -2,
        topk_blocks * block_size + 4,
        (rows, topk_tokens),
        dtype=torch.int32,
        device="npu",
    )
    expected = restore_mqa_indices(ids.clone(), blocks, block_size, impl="torch_native")
    actual = restore_mqa_indices(ids.clone(), blocks, block_size, impl="tilelang")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.extra_checks
def test_paged_mqa_replay_with_empty_requests():
    from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

    impl, ref = get_test_impls()
    if get_skip_acc_check() or impl == "torch_native":
        pytest.skip("replay requires an independent accuracy check on NPU")
    require_distinct_impls(prepare_paged_mqa_rows, impl, ref)

    final = torch.tensor([8, 12, 6], dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device="npu")
    pages = torch.arange(12, dtype=torch.int32, device="npu").reshape(3, 4)
    args = final, cu, pages, 5, 2
    prepare_paged_mqa_rows(*args, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = prepare_paged_mqa_rows(*args, impl=impl)
    for prefix in ([0, 2, 2, 4], [0, 0, 2, 2], [0, 0, 0, 0]):
        cu.copy_(torch.tensor(prefix, dtype=torch.int32))
        graph.replay()
        torch.testing.assert_close(
            out, prepare_paged_mqa_rows(*args, impl=ref), rtol=0, atol=0
        )
